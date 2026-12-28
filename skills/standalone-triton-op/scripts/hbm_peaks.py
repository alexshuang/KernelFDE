"""Streaming payload bandwidth, using the same workload as run_round's HBM probe."""

import torch
import triton
import triton.language as tl

from compute_peaks import TIMED_PASSES, WARMUP_PASSES, median_ms


BLOCKS = (4096, 8192, 16384)
WARPS = 4
WORD_BYTES = 4


@triton.jit
def _stream(buffer, checksums, READ: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    if READ:
        # A single checksum per block makes every read observable without a full copy.
        values = tl.load(buffer + offsets)
        tl.store(checksums + block, tl.sum(values, axis=0))
    else:
        tl.store(buffer + offsets, offsets.to(tl.uint32) * 2654435761)


def _working_set(cache_bytes):
    alignment = max(BLOCKS) * WORD_BYTES
    size = max(512 * 1024**2, 4 * cache_bytes)
    size = (size + alignment - 1) // alignment * alignment
    if size // WORD_BYTES >= 2**31:
        raise ValueError("Streaming offsets exceed the int32 range")
    return size


def measure(kind):
    if kind not in ("hbm_read", "hbm_write"):
        raise ValueError(f"Unknown bandwidth test: {kind}")
    read = kind == "hbm_read"
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    cache = getattr(device, "L2_cache_size", None) or getattr(device, "l2_cache_size", None)
    size = _working_set(cache or 0)
    words = size // WORD_BYTES
    buffer = torch.empty(words, device="cuda", dtype=torch.int32)
    checksums = torch.empty(words // min(BLOCKS), device="cuda", dtype=torch.int32)
    if read:
        # Back all pages with nonconstant data before any read is timed.
        buffer.random_()

    def sample(block):
        grid = (words // block,)
        duration = median_ms(lambda: _stream[grid](buffer, checksums, read, block, num_warps=WARPS))
        return {"block_elements": block, "duration_ms": duration,
                "bandwidth_gb_s": size / (duration * 1e6),
                "checksum_store_bytes_per_pass": grid[0] * WORD_BYTES if read else 0}

    samples, failures = [], []
    for block in BLOCKS:
        try:
            samples.append(sample(block))
        except (RuntimeError, ValueError) as error:
            failures.append({"block_elements": block, "reason": str(error)})
    if not samples:
        raise RuntimeError(f"No valid streaming measurement: {failures}")
    best = min(samples, key=lambda row: row["duration_ms"])
    if failures:
        best["failed_attempts"] = failures
    return {**best, "payload_bytes_per_pass": size, "reported_l2_bytes": cache or None,
            "method": "streaming_payload_median_gpu_events", "num_warps": WARPS,
            "warmup_passes": WARMUP_PASSES, "timed_passes": TIMED_PASSES}
