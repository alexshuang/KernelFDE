"""Carry immutable hardware measurements across benchmark rounds and verify their provenance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from run_round import (BUILD_ID, PROFILE_RUN, RESULTS, ROUND, RUN_ID, SHA256, _evidence_file, _file_digest,
                       _json_object, _replay_environment, _write_json)

if not Path(__file__).with_name("hardware_peaks.py").is_file():
    # In an extracted delivery the same standalone helpers are beside this module.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standalone-triton-op/scripts"))
import hardware_peaks


REPORT = "hardware-peaks.json"
IDENTITY = ("run_id", "build_id", "timestamp_utc", "hardware_id")
TYPES = {"bf16_matmul": ("torch.bfloat16",), "fp16_matmul": ("torch.float16",),
         "fp8_matmul": ("torch.float8_e4m3fn", "torch.float8_e4m3fnuz"), "fp32_vector": ("torch.float32",)}


def _positive(value):
    return type(value) in (float, int) and 0 < value <= sys.float_info.max


def _metric(kind, data):
    """Check the actual unit, payload and arithmetic path before using a rate."""
    if not isinstance(data, dict):
        return {"status": "failed", "reason": f"Missing {kind} measurement"}
    if data.get("status") in ("unsupported", "failed") and data.get("reason"):
        return {"status": data["status"], "reason": str(data["reason"])}
    ms = data.get("duration_ms")
    if kind.startswith("hbm_"):
        work, rate, scale = data.get("payload_bytes_per_pass"), data.get("bandwidth_gb_s"), 1e6
        checksum = data.get("checksum_store_bytes_per_pass")
        matches = data.get("method") == "streaming_payload_median_gpu_events" and (
            _positive(checksum) if kind == "hbm_read" else checksum == 0)
    else:
        work, rate, scale = data.get("flops_per_pass"), data.get("tflops"), 1e9
        matches = data.get("method") == "median_gpu_events" and data.get("input_dtype") in TYPES[kind]
        if kind == "fp32_vector":
            matches = matches and data.get("operation") == "tl.fma"
        else:
            matches = matches and data.get("operation") == ("torch._scaled_mm" if kind == "fp8_matmul" else "torch.mm")
    if (data.get("status") == "ok" and matches and all(map(_positive, (ms, work, rate)))
            and math.isclose(rate, work / (ms * scale), rel_tol=1e-6)):
        return {key: value for key, value in data.items() if key != "origin"}
    return {"status": "failed", "reason": f"Invalid {kind} method, work, duration or rate"}


@dataclass
class Report:
    raw: bytes
    record: dict
    reference: dict


def _validate(raw: bytes, run: dict, source: str, path: str = REPORT, expected: dict | None = None):
    data = json.loads(raw)
    env = run.get("environment")
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(env, dict):
        raise ValueError("Missing profiling environment or invalid peak report")
    measured = data.get("measurement_environment")
    hardware = hardware_peaks.hardware_id(env.get("device"))
    if (data.get("hardware_id") != hardware or hardware_peaks.hardware_id(data.get("device")) != hardware
            or not isinstance(measured, dict) or hardware_peaks.hardware_id(measured.get("device")) != hardware):
        raise ValueError(f"Peak report does not match measured hardware {hardware}")
    if not isinstance(env.get("runtime"), dict) or not env["runtime"] or env["runtime"] != measured.get("runtime"):
        raise ValueError("Peak measurement runtime differs from profiling runtime")
    if (not RUN_ID.fullmatch(str(data.get("run_id"))) or not BUILD_ID.fullmatch(str(data.get("build_id")))
            or not isinstance(data.get("timestamp_utc"), str)
            or datetime.fromisoformat(data["timestamp_utc"].replace("Z", "+00:00")).tzinfo is None):
        raise ValueError("Invalid peak run ID, build ID or timestamp")
    ref = {**{key: data[key] for key in IDENTITY}, "source": source, "path": path,
           "sha256": hashlib.sha256(raw).hexdigest()}
    if expected is not None and ref != expected:
        raise ValueError(f"Peak file or provenance changed: {path}")
    if expected is None and any(run.get(key) != data[key] for key in ("run_id", "build_id")):
        raise ValueError("Peak report belongs to a different profiling run or build")
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Missing hardware peak metrics")
    data["metrics"] = {kind: _metric(kind, metrics.get(kind)) for kind in hardware_peaks.METRICS}
    return Report(raw, data, ref)


def _current(case, run):
    path = f"output/{REPORT}"
    return _validate(_evidence_file(case, path).read_bytes(), run, "current", path)


def _read_reports(root, metadata, run):
    if not isinstance(metadata, dict) or metadata.get("source") not in ("current", "inherited", "remeasured"):
        reason = metadata.get("reason") if isinstance(metadata, dict) else None
        raise FileNotFoundError(reason or "No verified hardware peak report")
    refs = [metadata.get("report")]
    if "fallback" in metadata:
        if not isinstance(metadata["fallback"], list):
            raise ValueError("Invalid peak fallback list")
        refs.extend(metadata["fallback"])
    reports = []
    for index, ref in enumerate(refs):
        if (not isinstance(ref, dict) or ref.get("source") not in ("current", "inherited", "remeasured")
                or not SHA256.fullmatch(str(ref.get("sha256"))) or not index and ref["source"] != metadata["source"]):
            raise ValueError("Invalid peak reference")
        relative = REPORT if index == 0 else f"hardware-peaks-{ref.get('sha256')}.json"
        raw = _evidence_file(root, relative).read_bytes()
        reports.append(_validate(raw, run, ref["source"], relative, ref))
    return reports


def _load(root, run):
    if not (root / ROUND).is_file():
        return [_current(root, run)]
    plan = _json_object(_evidence_file(root, ROUND))
    record = plan
    if (root / RESULTS).is_file():
        record = _json_object(_evidence_file(root, RESULTS))
        if record.get("descriptor_sha256") != _file_digest(root / ROUND):
            raise ValueError("Peak references are not bound to this round")
    reports = _read_reports(root, record.get("hardware_peaks"), run)
    inherited = plan.get("hardware_peaks", {})
    if not isinstance(inherited, dict) or not isinstance(inherited.get("fallback", []), list):
        raise ValueError("Invalid inherited peak references")
    for item in reports:
        ref = item.reference
        if ref["source"] == "inherited":
            known = [inherited.get("report"), *inherited.get("fallback", [])]
            if not any(isinstance(old, dict) and dict(old, path=ref["path"]) == ref for old in known):
                raise ValueError("Inherited peak file is not pinned by round.json")
        else:
            baseline = _json_object(_evidence_file(root / "baseline", PROFILE_RUN))
            if (baseline.get("run_id") != record.get("baseline_run_id")
                    or any(baseline.get(key) != ref[key] for key in ("run_id", "build_id"))):
                raise ValueError("Peak file belongs to a different baseline run")
            _validate(item.raw, baseline, ref["source"])
    return reports


def _combine(reports):
    primary = reports[0]
    metrics = dict(primary.record["metrics"])
    for fallback in reports[1:]:
        for kind, data in fallback.record["metrics"].items():
            if metrics[kind]["status"] != "ok" and data["status"] == "ok":
                metrics[kind] = dict(data, origin=fallback.reference)
    return {**primary.record, **primary.reference, "metrics": metrics}


def load_peaks(root: Path, run: dict) -> dict:
    """Load verified peaks for a profiling directory or a round and the caller's measured run."""
    return _combine(_load(Path(root), run))


def _publish(root, reports, reason=None):
    """Keep raw evidence byte-for-byte, including any used to fill partial results."""
    refs, covered = [], set()
    for item in reports:
        valid = {key for key, value in item.record["metrics"].items() if value["status"] == "ok"}
        if refs and not valid - covered:
            continue
        covered.update(valid)
        name = REPORT if not refs else f"hardware-peaks-{item.reference['sha256']}.json"
        if (root / name).exists():
            existing = _evidence_file(root, name)
            digest = _file_digest(existing)
            if digest != item.reference["sha256"]:
                # Preserve the original file when a new measurement supersedes it.
                existing.replace(root / f"hardware-peaks-{digest}.json")
        if not (root / name).exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staged = Path(tmp) / name
                staged.write_bytes(item.raw)
                staged.replace(root / name)
        refs.append(dict(item.reference, path=name))
    result = ({"source": refs[0]["source"], "report": refs[0], "fallback": refs[1:]}
              if refs else {"source": "unavailable"})
    if reason:
        result["reason"] = reason
    return result


def inherit_peaks(incoming: Path, base: Path, staged: Path, run: dict) -> dict:
    """Pin the verified initial or returned report before creating the new baseline."""
    try:
        reports = ([_current(base, run)] if (base / "output" / REPORT).exists() else _load(incoming, run))
    except (ValueError, OSError) as error:
        return {"source": "unavailable", "reason": str(error)}
    for item in reports:
        item.reference["source"] = "inherited"
    return _publish(staged, reports)


def finish_peaks(root: Path, plan: dict, run: dict | None) -> dict:
    """Prefer same-run measurements, then verified history, then one independent suite."""
    if not run:
        return {"source": "unavailable", "reason": "No usable baseline run"}
    baseline = root / "baseline"
    reports = []
    reasons = []
    if (baseline / "output" / REPORT).exists():
        try:
            reports.append(_current(baseline, run))
        except (ValueError, OSError) as error:
            reasons.append(str(error))
    try:
        reports.extend(_read_reports(root, plan.get("hardware_peaks"), run))
    except (ValueError, OSError) as error:
        reasons.append(str(error))
    metrics = _combine(reports)["metrics"] if reports else {}
    missing = [key for key in hardware_peaks.METRICS if not metrics or metrics[key]["status"] == "failed"]
    if missing:
        reasons.append(f"Requested independent measurement for {', '.join(missing)}")
        try:
            fresh = hardware_peaks.collect(run, _replay_environment(baseline))
            raw = (json.dumps(fresh, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
            try:
                measured = _validate(raw, run, "remeasured")
            except ValueError:
                _write_json(root / "hardware-peaks-failed.json", fresh)
                raise
            reports.insert(0, measured)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            reasons.append(f"Measurement failed: {error}")
    return _publish(root, reports, " / ".join(reasons))
