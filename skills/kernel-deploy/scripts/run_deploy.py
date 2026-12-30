"""Replay a sealed deployment comparison and return only measurement evidence."""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile


PROTOCOL = {"timer": "cuda_graph", "unit": "us", "quantile": 0.5, "seed": 0,
            "warmup_ms": 25, "rep_ms": 100, "check_samples": 0}
CONFIG = re.compile(r"(.+?)/(configs?)/(?:[^/]+/)?([^/]+)-device=([^/=]+)\.json")


def configs(root, files):
    """Bind the native config map from ZIP contents (host) or verified files (device)."""
    maps, seen, folders = {}, set(), {}
    for path in files:
        match = CONFIG.fullmatch(path)
        if not match:
            continue
        prefix, folder, kernel, device = match.groups()
        if folders.setdefault(prefix, folder) != folder:
            raise ValueError(f"Conflicting configuration directories for {prefix}")
        identity = prefix, kernel, device
        data = files[path] if root is None else (Path(root) / path).read_bytes()
        value = json.loads(data)["config"]
        if not isinstance(value, dict) or identity in seen:
            raise ValueError(f"Invalid or duplicate configuration: {path}")
        seen.add(identity)
        maps[path] = value
    return maps


def _pairs(plan):
    for candidate in plan["candidates"]:
        for group, control in (("old", "baseline"), ("new", "source")):
            for name, spec in plan[group].items():
                yield (candidate, control, name), spec


def _ratio(before, after):
    return Decimal(str(median(after))) / Decimal(str(median(before)))


def _needs_repeat(before, after):
    return Decimal("1.02") <= _ratio(before[:3], after[:3]) <= Decimal("1.04")


def _numbers(samples):
    return (isinstance(samples, list) and len(samples) in (3, 5)
            and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples))


def _check_device(plan, label):
    targets = {CONFIG.fullmatch(p).group(4) for p in plan["configs"] if p.startswith("source/")}
    if targets and label not in targets:
        raise ValueError("Device does not match optimized source config")


def _check_route(plan, name, spec, directory, sample, label):
    error = sample["max_abs_error"]
    if (sample["correctness"] != "passed" or type(sample["rows"]) is not int
            or sample["rows"] != spec["batch"] or sample["rows"] <= 0
            or type(error) not in (float, int) or not math.isfinite(error) or error < 0):
        raise ValueError(f"{directory}: missing full reference check")
    route = sample["route"]
    if not isinstance(route, list) or not route:
        raise ValueError(f"{directory}: missing kernel route")
    role = directory.split("/")[-1]
    expected = plan.get("routes", {}).get(role, {}).get(name)
    if role == "dispatched" and not expected:
        raise ValueError(f"{directory}: missing planned route")
    if expected is not None and [step["kernel"] for step in route] != expected:
        raise ValueError(f"{directory}: unexpected kernel route")
    lookup = {}
    for path, entries in plan["configs"].items():
        prefix, _, kernel, device = CONFIG.fullmatch(path).groups()
        if prefix == directory and device == label:
            lookup[kernel] = entries
    hits = set()
    for index, item in enumerate(route):
        kernel, key, options = item["kernel"], item["key"], item["options"]
        if (not isinstance(kernel, str) or not kernel or not isinstance(key, str) or not key
                or type(item["fused"]) is not bool or type(item["trusted"]) is not bool
                or item["fused"] and (index != 0 or len(route) != 1 or spec.get("max_kv_splits", 1) != 1)
                or item["trusted"] and (not item["fused"] or item["block_n"] != 64)):
            raise ValueError(f"{directory}: invalid launch evidence")
        if options != lookup.get(kernel, {}).get(key):
            raise ValueError(f"{directory}: wrong device, key or config for {kernel}")
        if options is not None:
            if (not isinstance(options, dict) or not options
                    or any(type(v) is not int for v in options.values())
                    or "BLOCK_N" in options and options["BLOCK_N"] != item["block_n"]):
                raise ValueError(f"{directory}: invalid launch options")
            hits.add(kernel)
    if directory == "source" and lookup and not hits:
        raise ValueError("Optimized source missed its target configuration")
    return hits


def _compare(plan, identifier, spec, row, label):
    candidate, control, name = identifier
    if "error" in row:
        raise ValueError(row["error"])
    first, second = row["control"], row["trial"]
    original_hits = _check_route(plan, name, spec, control, first, label)
    new_hits = _check_route(plan, name, spec, "candidates/" + candidate, second, label)
    if candidate == "merged" and name not in plan.get("routes", {}).get(candidate, {}):
        def signature(sample):
            return [(s["kernel"], s["key"], s["fused"]) for s in sample["route"]]

        if signature(first) != signature(second):
            raise ValueError("Unexpected merged route or config key change")
    if original_hits and not new_hits:
        raise ValueError("Candidate lost all native config hits")
    for kernel in original_hits - new_hits:
        if any(step["kernel"] == kernel for step in second["route"]):
            raise ValueError(f"Candidate lost config for {kernel}")
    before, after = first["p50_us"], second["p50_us"]
    if not _numbers(before) or not _numbers(after) or len(before) != len(after):
        raise ValueError("Incomplete or invalid latency samples")
    if len(before) != (5 if _needs_repeat(before, after) else 3):
        raise ValueError("Unexpected round count")
    ratio = _ratio(before, after)
    return {"case": name, "reference": control, "reference_us": median(before),
            "candidate_us": median(after), "change_percent": float((ratio - 1) * 100),
            "passed": ratio <= Decimal("1.03")}


def _validate(plan, results):
    if "error" in results:
        raise ValueError(results["error"])
    raw = (json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if (results["schema_version"] != 1 or results["id"] != plan["id"]
            or results["deploy_sha256"] != hashlib.sha256(raw).hexdigest()
            or not re.fullmatch(r"[0-9a-f]{32}", results["run_id"])
            or results["protocol"] != PROTOCOL):
        raise ValueError("Return is not bound to this deployment and timing protocol")
    env = results["environment"]
    if not all(isinstance(env[k], str) and env[k] for k in ("device", "label", "torch", "triton")):
        raise ValueError("Missing device or runtime")
    _check_device(plan, env["label"])
    candidates = plan["candidates"]
    if (not plan["new"] or not candidates or len(candidates) != len(set(candidates))
            or not set(candidates) <= {"merged", "dispatched"}):
        raise ValueError("No valid deployment comparison")
    rows = results["measurements"]
    observed = {(row["candidate"], row["reference"], row["case"]): row for row in rows}
    if len(rows) != len(observed) or observed.keys() != {key for key, _ in _pairs(plan)}:
        raise ValueError("Missing, duplicate or unexpected deployment measurements")
    return observed


def decide(plan: dict, results: dict) -> dict:
    """Recompute per-case decisions on the host. Never use a recorded winner."""
    decision = {"winner": None, "candidates": {}, "reasons": []}
    invalid = (ValueError, KeyError, TypeError, AttributeError, ArithmeticError)
    try:
        observed = _validate(plan, results)
    except invalid as error:
        decision["reasons"].append(str(error))
        return decision
    for key, spec in _pairs(plan):
        candidate, control, name = key
        report = decision["candidates"].setdefault(candidate, {"cases": [], "reasons": []})
        try:
            case = _compare(plan, key, spec, observed[key], results["environment"]["label"])
            report["cases"].append(case)
            if not case["passed"]:
                report["reasons"].append(f"{control}/{name}: latency increased by more than 3%")
        except invalid as error:
            report["reasons"].append(f"{control}/{name}: {error}")
    for candidate in ("merged", "dispatched"):
        if candidate in decision["candidates"]:
            report = decision["candidates"][candidate]
            report["passed"] = bool(report["cases"]) and not report["reasons"]
            if report["passed"] and decision["winner"] is None:
                decision["winner"] = candidate
    if not decision["winner"]:
        decision["reasons"].append("No candidate passed every case")
    return decision


def _time(fn):
    import torch
    import triton.testing

    deadline = time.perf_counter() + PROTOCOL["warmup_ms"] / 1000
    while time.perf_counter() < deadline:
        fn()
        torch.cuda.synchronize()
    value, _, _ = triton.testing.do_bench_cudagraph(fn, rep=PROTOCOL["rep_ms"], quantiles=[0.5, 0.2, 0.8])
    us = float(value) * 1000
    if not math.isfinite(us) or us <= 0:
        raise ValueError("Invalid graph latency")
    return us


def alternate(control, trial):
    times = [[], []]
    for index in range(5):
        for side in (index % 2, 1 - index % 2):
            times[side].append(_time((control, trial)[side]))
        if index == 2 and not _needs_repeat(*times):
            break
    return times


def _measure(root, plan, key, spec, device, run_id):
    import correctness_check as checker

    candidate, control, name = key
    layout = spec["layout"]
    os.environ["SGLANG_KV_LAYOUT_HCU_FA"] = "false" if layout == "nhd" else "true"
    stem, entry = plan["stem"], plan["entry"]
    directory = root / "candidates" / candidate
    role = f"{run_id}_{candidate}_{layout}"
    bench = checker.load_module(directory, "bench_" + stem, role)
    oracle = checker.load_module(root / "source", "bench_" + stem, f"{run_id}_source_{layout}")
    before = checker.load_module(root / control, stem, f"{run_id}_{control}_{layout}")
    after = checker.load_module(directory, stem, role)
    inputs = checker.make_inputs(bench, name, spec, device)
    first = checker.check(before, entry, inputs, oracle)
    second = checker.check(after, entry, inputs, oracle)
    first["p50_us"], second["p50_us"] = alternate(
        lambda: getattr(before, entry)(**inputs), lambda: getattr(after, entry)(**inputs))
    return {"control": first, "trial": second}


def _verify(root, plan):
    files = plan["files"]
    for path, sha in files.items():
        target = root / path
        if (not target.resolve().is_relative_to(root.resolve()) or target.is_symlink()
                or hashlib.sha256(target.read_bytes()).hexdigest() != sha):
            raise ValueError(f"Deployment file mismatch: {path}")
    for subdir in ("baseline", "source", "candidates"):
        for path in (root / subdir).rglob("*"):
            if (path.is_file() and path.suffix in {".py", ".json"}
                    and path.relative_to(root).as_posix() not in files):
                raise ValueError(f"Unexpected deployment file: {path}")
    if configs(root, files) != plan["configs"]:
        raise ValueError("Deployment config map mismatch")


def _execute(root, plan, results, selected_device):
    import torch
    import triton
    from triton.runtime import driver

    device = torch.device(selected_device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    arch = driver.active.get_current_target().arch
    units = torch.cuda.get_device_properties(device).multi_processor_count
    results["environment"] = {
        "device": torch.cuda.get_device_name(device), "label": f"{arch}_cu{units}",
        "index": torch.cuda.current_device(), "torch": str(torch.__version__),
        "triton": str(triton.__version__), "runtime": torch.version.hip or torch.version.cuda,
    }
    _check_device(plan, results["environment"]["label"])
    with torch.no_grad():
        for key, spec in _pairs(plan):
            candidate, control, name = key
            row = {"candidate": candidate, "reference": control, "case": name}
            results["measurements"].append(row)
            try:
                row.update(_measure(root, plan, key, spec, device, results["run_id"]))
                print(f"{candidate} vs {control}, {name}: {row['trial']['p50_us']} us", flush=True)
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
                print(f"{candidate} vs {control}, {name}: {row['error']}", flush=True)


def run(root, device="cuda:0"):
    raw = (root / "deploy.json").read_bytes()
    plan = json.loads(raw)
    name = plan["id"]
    if not name or Path(name).name != name or "\\" in name:
        raise ValueError("Invalid deployment identifier")
    results = {"schema_version": 1, "id": name, "deploy_sha256": hashlib.sha256(raw).hexdigest(),
               "run_id": uuid4().hex, "protocol": PROTOCOL, "measurements": []}
    try:
        _verify(root, plan)
        _execute(root, plan, results, device)
        _verify(root, plan)
    except Exception as error:
        results["error"] = f"{type(error).__name__}: {error}"
    results["decision"] = decide(plan, results)
    data = (json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    (root / "results.json").write_bytes(data)
    output = root / f"{name}-return.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("results.json", data)
    print(json.dumps(results["decision"], ensure_ascii=False), flush=True)
    print(f"Return {output}", flush=True)
    return results


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    result = run(Path(__file__).resolve().parent, parser.parse_args().device)
    raise SystemExit(0 if result["decision"]["winner"] else 1)
