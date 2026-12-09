"""Measure single-device streaming read and write bandwidth with Triton."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import tempfile

import torch
import triton
import triton.language as tl


MIB = 1024 * 1024
ELEMENT_BYTES = 4
BLOCK_SIZES = (4096, 8192, 16384)
NUM_WARPS = 4
WARMUP_PASSES = 5
TIMED_PASSES = 20


@triton.jit
def _stream_read(source, checksums, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(source + offsets)
    # Consume every loaded word without producing a second full-size stream.
    tl.store(checksums + block, tl.sum(values, axis=0))


@triton.jit
def _stream_write(destination, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    values = offsets.to(tl.uint32) * 2654435761
    tl.store(destination + offsets, values)


def _device_identity(index):
    properties = torch.cuda.get_device_properties(index)
    target = triton.runtime.driver.active.get_current_target()
    identity = {
        "device": {
            "arch": str(target.arch),
            "compute_units": properties.multi_processor_count,
            "name": properties.name,
            "index": index,
            "warp_size": target.warp_size,
        },
        "runtime": {
            "backend": target.backend,
            "hip": torch.version.hip,
            "os": platform.system(),
            "os_release": platform.release(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
        },
    }
    cache_bytes = getattr(properties, "L2_cache_size", None) or getattr(properties, "l2_cache_size", None)
    return identity, cache_bytes


def _check_identity(identity, expected):
    for section, fields in identity.items():
        reference = expected[section]
        for field, actual in fields.items():
            if field not in reference or reference[field] != actual:
                raise ValueError(
                    f"HBM {section}.{field}={actual!r} differs from replay's {reference.get(field)!r}"
                )


def _median_ms(launch):
    for _ in range(WARMUP_PASSES):
        launch()
    torch.cuda.synchronize()
    timers = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(TIMED_PASSES)]
    for start, stop in timers:
        start.record()
        launch()
        stop.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(stop) for start, stop in timers]
    if any(not math.isfinite(sample) or sample <= 0 for sample in samples):
        raise ValueError("Expected positive finite GPU event durations")
    return median(samples)


def measure(expected=None):
    if not torch.cuda.is_available():
        raise RuntimeError("No accelerator is available to PyTorch")
    index = torch.cuda.current_device() if expected is None else expected["device"]["index"]
    with torch.cuda.device(index):
        identity, cache_bytes = _device_identity(torch.cuda.current_device())
        if expected is not None:
            _check_identity(identity, expected)
        alignment = max(BLOCK_SIZES) * ELEMENT_BYTES
        working_set_bytes = triton.cdiv(max(512 * MIB, 4 * (cache_bytes or 0)), alignment) * alignment
        # Keep offsets within int32 even if an unusual device reports a large L2.
        if working_set_bytes // ELEMENT_BYTES >= 2 ** 31:
            raise ValueError("HBM working set exceeds the kernel's supported offset range")
        device = torch.device("cuda", index)
        size = working_set_bytes // ELEMENT_BYTES
        buffer = torch.empty(size, dtype=torch.int32, device=device)
        checksums = torch.empty(size // min(BLOCK_SIZES), dtype=torch.int32, device=device)
        results = {"read": [], "write": []}
        for block in BLOCK_SIZES:
            grid = (size // block,)

            def read():
                _stream_read[grid](buffer, checksums, block, num_warps=NUM_WARPS)

            def write():
                _stream_write[grid](buffer, block, num_warps=NUM_WARPS)

            # Fault in the buffer outside the read timings.
            write()
            for direction, launch in (("read", read), ("write", write)):
                duration_ms = _median_ms(launch)
                results[direction].append({
                    "bandwidth_gb_s": working_set_bytes / (duration_ms * 1e6),
                    "duration_ms": duration_ms,
                    "payload_bytes_per_pass": working_set_bytes,
                    "checksum_store_bytes_per_pass": grid[0] * ELEMENT_BYTES if direction == "read" else 0,
                    "block_elements": block,
                    "num_warps": NUM_WARPS,
                })
        return {
            "schema": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **identity,
            "working_set_bytes": working_set_bytes,
            "reported_l2_bytes": cache_bytes or None,
            "visibility": {
                name: os.environ[name] for name in
                ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
                if name in os.environ
            },
            "timing": {
                "method": "median_gpu_events",
                "warmup_passes": WARMUP_PASSES,
                "timed_passes": TIMED_PASSES,
            },
            "metric": "streaming_payload_gb_s",
            **{direction: max(samples, key=lambda sample: sample["bandwidth_gb_s"])
               for direction, samples in results.items()},
        }


def _write_report(path, report):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                     dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--expected-profile", type=Path,
                        help="Validate against recorded device and runtime metadata instead of using the active device.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.expected_profile is None:
        report = measure()
    else:
        expected = json.loads(args.expected_profile.read_bytes())
        report = measure(expected.get("environment", expected))
        if "environment" in expected:
            report["baseline_run_id"] = expected["run_id"]
            report["baseline_build_id"] = expected["build_id"]
    _write_report(args.output, report)
    read_gb_s = report["read"]["bandwidth_gb_s"]
    write_gb_s = report["write"]["bandwidth_gb_s"]
    print(f"HBM streaming payload bandwidth: read {read_gb_s:.1f} GB/s, write {write_gb_s:.1f} GB/s")


if __name__ == "__main__":
    main()
