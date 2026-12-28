"""Collect same-device microbenchmarks after profiling, outside the replay process."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


METRICS = ("hbm_read", "hbm_write", "bf16_matmul", "fp16_matmul", "fp8_matmul", "fp32_vector")


def hardware_id(device):
    if not isinstance(device, dict):
        raise ValueError("Missing profiling device metadata")
    arch = device.get("arch")
    units = device.get("compute_units")
    if (not isinstance(arch, str) or not arch.strip() or arch.lower() in ("none", "unknown")
            or type(units) is not int or units <= 0):
        raise ValueError("Expected device.arch and a positive device.compute_units")
    return f"{arch}_cu{units}"


def _check_device(expected, actual):
    observed = hardware_id(actual)
    if observed != expected:
        raise ValueError(f"Measured device {observed} differs from profiling device {expected}")


def _measure(kind):
    import compute_peaks

    try:
        if kind.startswith("hbm_"):
            import hbm_peaks

            result = hbm_peaks.measure(kind)
        else:
            result = compute_peaks.measure(kind)
    except compute_peaks.UnsupportedError as error:
        return {"status": "unsupported", "reason": str(error)}
    return {"status": "ok", **result}


def _worker(index, expected, kinds):
    import torch
    from profile_environment import write_profile_environment

    if any(kind not in METRICS for kind in kinds):
        raise ValueError("Unexpected hardware measurement")
    with torch.cuda.device(index):
        metadata = Path("measurement.json")
        write_profile_environment(metadata)
        _check_device(expected, json.loads(metadata.read_bytes())["device"])
        for kind in kinds:
            # Preserve completed items even if the next driver call aborts the process.
            Path("current").write_text(kind, encoding="ascii")
            try:
                data = json.dumps(_measure(kind), allow_nan=False)
            except Exception as error:
                data = json.dumps({"status": "failed", "reason": f"{type(error).__name__}: {error}"})
            Path(kind).write_text(data, encoding="utf-8")


def _run_suite(device, expected, environment):
    index = device.get("index")
    if type(index) is not int or index < 0:
        raise ValueError("Missing or invalid profiling device index")
    results = {}
    with tempfile.TemporaryDirectory(prefix="profile-peaks-") as scratch:
        work = Path(scratch)
        env = {**os.environ, **environment, "TRITON_DUMP_DIR": scratch,
               "TRITON_CACHE_DIR": str(work / "cache")}
        # Follow prof.sh's python lookup, even if the outer builder was launched with python3.
        python = shutil.which("python", path=env.get("PATH")) or "python"
        pending = METRICS
        while pending:
            current = work / "current"
            current.unlink(missing_ok=True)
            command = [python, "-B", str(Path(__file__).resolve()), str(index), expected, *pending]
            process = subprocess.run(command, cwd=work, env=env, capture_output=True)
            failure = process.stderr.decode("utf-8", errors="replace").strip().splitlines()
            failure = failure[-1][-1000:] if failure else ""
            reason = failure or f"Measurement process exited with code {process.returncode} without a result"
            last = current.read_text(encoding="ascii") if current.exists() else None
            # A native abort can leave the GPU context unusable. Resume only unstarted items.
            count = pending.index(last) + 1 if process.returncode and last in pending else len(pending)
            for kind in pending[:count]:
                try:
                    results[kind] = json.loads((work / kind).read_bytes())
                except (FileNotFoundError, ValueError):
                    results[kind] = {"status": "failed", "reason": reason}
            pending = pending[count:]
        path = work / "measurement.json"
        observed = json.loads(path.read_bytes()) if path.is_file() else {}
    return results, observed


def collect(run, environment):
    """Return one report for the validated profile run, including unavailable metrics."""
    profile = run["environment"]
    device = profile.get("device") or {}
    identifier, observed = None, {}
    try:
        identifier = hardware_id(device)
        results, observed = _run_suite(device, identifier, environment)
    except (ValueError, OSError) as error:
        results = {kind: {"status": "failed", "reason": str(error)} for kind in METRICS}
    rates = []
    for kind, result in results.items():
        if result["status"] == "ok":
            key, unit = ("bandwidth_gb_s", "GB/s") if kind.startswith("hbm_") else ("tflops", "TFLOP/s")
            rates.append(f"{kind}={result[key]:.2f} {unit}")
        else:
            print(f"Hardware peaks: {kind} {result['status']}: {result['reason']}", file=sys.stderr)
    if rates:
        print(f"Hardware peaks ({identifier}): {', '.join(rates)}", file=sys.stderr)
    return {
        "schema_version": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run["run_id"], "build_id": run["build_id"],
        "hardware_id": identifier, "device": device, "measurement_environment": observed,
        "metrics": results,
    }


if __name__ == "__main__":
    _worker(int(sys.argv[1]), sys.argv[2], sys.argv[3:])
