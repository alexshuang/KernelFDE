"""Portable manifest, trace and capture verification. No device needed without --replay."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line] if path.is_file() else []


def inside(root, rel):
    path = (root / rel).resolve()
    path.relative_to(root)
    return path


def check_interface(script, cfg, cmd):
    """Verify public options without loading SGLang or resolving hardware defaults."""
    def run(*args):
        return subprocess.check_output(cmd + list(args), cwd=script.parent,
                                       encoding="utf-8", env=utf8_env())

    help_text = run("-h")
    if (script.name not in help_text or "--worker" in help_text
            or script.with_suffix(".json").name in help_text or run("--help") != help_text):
        raise ValueError(f"incorrect launcher help: {script}")
    glm = any(c["family"] in ("glm", "hy4") for c in cfg["cases"])
    if cfg.get("format") == "sizes":
        for flag in ("--all-cases", "--input-len", "--bs" if cfg["stage"] == "decode" else "--q-tokens"):
            if flag not in help_text:
                raise ValueError(f"missing size selector {flag} in {script}")
    for flag in ("--dsa-prefill-backend", "--dsa-decode-backend"):
        if (flag in help_text) != glm:
            raise ValueError(f"incorrect visibility for {flag} in {script}")
    if not glm:
        return
    choices = cfg["dsa_choices"]
    if "dsa triton,triton" in help_text:
        short = json.loads(run("dsa", "triton,triton", "--dry-run"))
        long = json.loads(run("--attention-backend", "dsa", "--dsa-prefill-backend", "triton",
                              "--dsa-decode-backend", "triton", "--dry-run"))
        if short != long or short["dsa_options"] != dict.fromkeys(choices, "triton"):
            raise ValueError(f"DSA sub-backend syntax mismatch: {script}")
        for group in short["groups"]:
            for case in group["cases"]:
                if case.get("unsupported_reason") or not cfg["capture_attention"]:
                    continue
                expected = ("triton_sparse_mla_decode_splitk" if case["phase"] in ("decode", "draft_decode")
                            else "triton_sparse_mla_fwd")
                if expected not in case["targets_to_capture"]:
                    raise ValueError(f"missing DSA candidate {expected} in {script}/{case['id']}")


def check_host(folder, item, shell):
    script = inside(folder, item["script"])
    cfg = read(script.with_suffix(".json"))
    if cfg.get("schema") != 2:
        raise ValueError(f"expected a native module plan: {script}")
    if (cfg["workbook"], cfg["sheet"]) != (item["workbook"], item["sheet"]):
        raise ValueError(f"source mismatch: {script}")
    if not script.read_bytes().startswith(b"#!/bin/sh\n"):
        raise ValueError(f"invalid POSIX script: {script}")
    if shell:
        subprocess.run([shell, "-n", script.name], cwd=script.parent, check=True)
    defaults = {"glm": "dsa", "v4": "dsv4", "hy4": "dsa"}
    cases = cfg["cases"]
    scheduled = [c for c in cases if c.get("default_selected", True)]
    if (len(cases) != int(item["cases"]) or len(scheduled) != int(item.get("default_cases", item["cases"]))
            or not scheduled):
        raise ValueError(f"manifest count mismatch: {script}")
    launcher = [sys.executable, "-B", "module_runner.py", script.with_suffix(".json").name]
    check_interface(script, cfg, launcher)
    checks = [(backend, []) for backend in (None, "triton", "fa3", "dsa", "dsv4")]
    # Also exercise every source slice omitted from the default profile.
    if cfg.get("format") == "sizes":
        checks.append((None, ["--all-cases"]))
    elif len(scheduled) < len(cases):
        checks.append((None, ["--one-chunk"]))
    for requested, options in checks:
        expected = cases if options else scheduled
        cmd = launcher.copy()
        if requested is not None:
            cmd.append(requested)
        plan = json.loads(subprocess.check_output(cmd + options + ["--dry-run"], cwd=script.parent,
                                                  encoding="utf-8", env=utf8_env()))
        planned = [c for group in plan["groups"] for c in group["cases"]]
        if plan.get("dsa_options") or any("dsa_prefill_backend" in c or "dsa_decode_backend" in c
                                          for c in planned):
            raise ValueError(f"implicit DSA options injected into {script}")
        actual = {c["id"]: c for c in planned}
        if not plan["profile"] or plan["repeat"] != 5:
            raise ValueError(f"unexpected timing defaults: {script}")
        selected = {requested or defaults.get(c["family"], "triton") for c in expected}
        if (plan["backend"] != (next(iter(selected)) if len(selected) == 1 else "mixed")
                or plan["requested_backend"] != requested or set(actual) != {c["id"] for c in expected}
                or len(planned) != len(expected)):
            raise ValueError(f"dry-run mismatch: {script}/{requested}")
        for c in expected:
            row = actual[c["id"]]
            if (row["source_group"], row["public_group"]) != (c["group"], c["public_group"]):
                raise ValueError(f"unstable group: {script}/{c['id']}")
            required = defaults.get(c["family"])
            backend = requested or required or "triton"
            if (row["backend"] != backend or row["requested_backend"] != requested
                    or not row.get("backend_reason") or c["default_backend"] != (required or "triton")):
                raise ValueError(f"backend mismatch: {script}/{c['id']}/{requested}")
            conflict = backend != required if required else backend in defaults.values()
            blocked = (conflict or c.get("unsupported_reason")
                       or c["native"].get("blocked_backends", {}).get(backend))
            if row.get("unsupported_reason"):
                if row["forwards"] or row["targets_to_capture"]:
                    raise ValueError(f"unsupported module scheduled: {script}/{c['id']}")
                if not blocked:
                    raise ValueError(f"unplanned rejection: {script}/{c['id']}: {row['unsupported_reason']}")
            elif row["forwards"] == 0 or blocked:
                raise ValueError(f"empty execution: {script}/{c['id']}")
            elif cfg["stage"] == "prefill" and "default_selected" in c and (
                row["forwards"] != 1 or not row.get("selection_reason") or not any(
                    chunk["chunk_index"] == row.get("selected_chunk_index")
                    and chunk["query_lens"] == row.get("query_lens")
                    and chunk["position_lens"] == row.get("prefix_lens")
                    for chunk in c["chunks"])):
                raise ValueError(f"invalid prefill selection: {script}/{c['id']}")
            elif cfg["capture_attention"] and not row["targets_to_capture"]:
                raise ValueError(f"missing capture targets: {script}/{c['id']}/{backend}")
            elif any(t.get("backend") not in (None, backend) for t in row["capture_candidates"]):
                raise ValueError(f"wrong capture backend: {script}/{c['id']}/{backend}")
            elif (c.get("unsupported_reason") or not row["native"]["source"].get("sha256")
                  or row["native"]["source"]["class_name"] != c["native"]["class_name"]):
                raise ValueError(f"native class mismatch: {script}/{c['id']}")
    return cfg, script


def utf8_env():
    import os
    env = dict(os.environ, PYTHONUTF8="1", DUMP_INPUTS="1")
    env.pop("PAGE_SIZE", None)
    return env


def _verify_native(expected, row):
    """Bind the executed class to the sheet and to the worker's independent load."""
    actual = row.get("runtime", {}).get("native") or {}
    loaded = row.get("native") or {}
    # V4 can inherit forward from another file while the alias stays unchanged.
    def digests(source):
        return {k: v["sha256"] for k, v in source.get("variants", {}).items()}

    changed = actual.get("sha256") != expected["sha256"] or digests(actual) != digests(expected)
    # Older, exact runs predate match metadata and the separate load record.
    keys = ("module", "class_name", "sha256", "forward_line", "expected_sha256", "match", "variants")
    if changed or "native" in row:
        if any(loaded.get(k) != actual.get(k) for k in keys):
            raise ValueError(f"native source mismatch at worker load: {row['id']}")
    if (not actual.get("sha256")
            or any(actual.get(k) != expected[k] for k in ("module", "class_name"))
            or not isinstance(actual.get("forward_line"), int) or actual["forward_line"] <= 0
            or (not changed and actual["forward_line"] != expected["forward_line"])
            or actual.get("match", "exact") != ("compatible" if changed else "exact")
            or actual.get("expected_sha256", None if changed else actual["sha256"]) != expected["sha256"]):
        raise ValueError(f"native source mismatch: {row['id']}")
    return actual


def verify_run(run, script, args, baseline):
    from module_replay import metadata

    result = read(run / "result.json")
    plans = {c["id"]: c for c in read(script.with_suffix(".json"))["cases"]}
    rows = {c["id"]: c for c in result["cases"]}
    scheduled = {c["id"]: c for g in result["groups"] for c in g["cases"]}
    if (len(rows) != len(result["cases"]) or not rows.keys() <= plans.keys()
            or rows.keys() != {c["id"] for g in result["groups"] for c in g["cases"]}):
        raise ValueError("unexpected, duplicated or missing run cases")
    # Verify the device source before replaying any sample from that run.
    sources = {cid: _verify_native(plans[cid]["native"]["source"], r)
               for cid, r in rows.items() if r["status"] == "EXECUTED"}
    samples = lines(run / "captures.jsonl")
    forwards = lines(run / "forwards.jsonl")
    replayed = set()
    for sample in samples:
        pt = Path(sample["path"])
        cid = sample["case_id"]
        if cid not in rows:
            raise ValueError(f"unknown sample case: {pt}")
        if cid in sources and (sample.get("native_sha256") != sources[cid]["sha256"]
                               or sample.get("backend") != scheduled[cid]["backend"]):
            raise ValueError(f"wrong sample source: {cid}")
        if "replay_match" in sample:
            from module_replay import digest, file_digest, sample_difference, validate_launch_record
            if "host_function" in sample:
                validate_launch_record(sample)
            if not sample["replay_match"] and not sample.get("layout_sha256"):
                # A pre-existing native PT can lack its original layout. It
                # can be counted as a cache hit but cannot prove this run.
                if not sample.get("replay_reason") or file_digest(pt) != sample["pt_sha256"]:
                    raise ValueError(f"unverified sample changed: {pt}")
                continue
        info = metadata(pt)
        if "replay_match" in sample:
            difference = sample_difference(info, sample)
            if (info["case_id"] != sample["sample_case_id"] or digest(info) != sample["layout_sha256"]
                    or (sample["new"] and info["case_id"] != sample["case_id"])
                    or info["pt_sha256"] != sample["pt_sha256"]
                    or sample["replay_match"] != (not difference) or difference != sample["replay_reason"]):
                raise ValueError(f"inconsistent native sample reference: {pt}")
            if difference:
                continue
        elif (info["target"] != sample["target"] or info["case_id"] != sample["case_id"]
                or info.get("native_sha256") != sample.get("native_sha256")
                or any(info[k] != sample[k] for k in
                       ("pt_sha256", "tensors", "arguments_sha256"))):
            raise ValueError(f"sample binding mismatch: {pt}")
        elif "host_function" in info or "host_function" in sample:
            # Mixed packages may contain older, unchanged non-Triton workbooks.
            from module_replay import validate_launch_record
            validate_launch_record(sample)
            if any(info.get(k) != sample.get(k) for k in (
                "host_function", "kernels", "kernels_verified", "kernel_verification_reason"
            )):
                raise ValueError(f"host launch evidence mismatch: {pt}")
        if args.replay and pt not in replayed:
            subprocess.run([sys.executable, "-B", str(script.parent / "module_replay.py"),
                            str(pt)], check=True)
            replayed.add(pt)
    for cid, r in rows.items():
        backend = scheduled[cid]["backend"]
        if (r["backend"] != backend or
                backend != (result["requested_backend"] or plans[cid]["default_backend"])):
            raise ValueError(f"incorrect backend selection: {cid}")
        if plans[cid].get("unsupported_reason") or scheduled[cid].get("unsupported_reason"):
            if (r["status"] != "UNSUPPORTED" or not r.get("reason")
                    or any(s["case_id"] == cid for s in samples)
                    or any(s["id"] == cid for s in forwards)):
                raise ValueError(f"expected skipped module without forward or sample: {cid}")
            continue
        if r["status"] != "EXECUTED":
            continue
        records = [s for s in samples if s["case_id"] == cid]
        hosts = [s for s in records if "host_function" in s]
        if hosts:
            # Successful execution/replay does not retroactively prove a missing launch.
            r["kernels_verified"] = all(s["kernels_verified"] for s in hosts)
            reasons = [s["kernel_verification_reason"] for s in hosts if not s["kernels_verified"]]
            r["kernel_verification_reason"] = " | ".join(dict.fromkeys(reasons))
        measured = [s for s in forwards if s["id"] == cid and s["measure"]]
        if plans[cid].get("format") == "sizes":
            c = plans[cid]
            for step in measured:
                witness = step["observed"].get("worksheet", {})
                if (witness.get("role") != c["phase"] or witness.get("stage") != c["source_stage"]
                        or witness.get("cell") != c["shape_cell"] or witness.get("logical_layer") != c["logical_layer"]
                        or witness.get("q_tokens") != c["q_tokens"] or witness.get("q_shape") != c["logical_shapes"][0]
                        or sum(step["query_lens"]) != c["q_tokens"]
                        or witness.get("q_at_module") != step["observed"]["attention"][0]):
                    raise ValueError(f"inconsistent worksheet and native attention evidence: {cid}")
        if backend == "dsa" and "dsa_options" in result:
            options = result["dsa_options"]
            if (r["runtime"].get("dsa_options") != options
                    or any(r["runtime"].get(k) != v for k, v in options.items())):
                raise ValueError(f"DSA request and runtime differ: {cid}")
            for step in measured:
                obs = step["observed"]
                if (step.get("dsa_options") != options or not obs.get("forward_mode")
                        or not obs.get("dsa_impl") or not obs.get("dsa_entry") or not obs.get("dsa_calls")):
                    raise ValueError(f"incomplete DSA dispatch evidence: {cid}")
        if (not measured or r["measured_forwards"] != len(measured)
                or r["runtime"]["backend"] != backend or any(m.get("backend") != backend for m in measured)
                or r["runtime"]["layer_count"] != 1):
            raise ValueError(f"incomplete runtime evidence: {cid}")
        if r["capture"] in ("VERIFIED", "REUSED_UNVERIFIED") and (not records or len(records) != r["sample_count"]):
            raise ValueError(f"capture count mismatch: {cid}")
        if any(not s.get("replay_match", True) for s in records):
            r.update(capture="REUSED_UNVERIFIED", replay="UNVERIFIED")
        elif records and args.replay:
            r["replay"] = "VERIFIED"
        if r["profile"] in ("VERIFIED", "PARTIAL", "NO_DEVICE_EVENTS"):
            if not r["traces"]:
                raise ValueError(f"missing profile: {cid}")
            missing = sum(t["kernels"] == 0 for t in r["traces"])
            expected_profile = ("NO_DEVICE_EVENTS" if missing == len(r["traces"])
                                else "PARTIAL" if missing else "VERIFIED")
            if r["profile"] != expected_profile:
                raise ValueError(f"inconsistent profile status: {cid}")
            for entry in r["traces"]:
                trace = Path(entry["trace"])
                with gzip.open(trace, "rt", encoding="utf-8") as f:
                    events = json.load(f)["traceEvents"]
                count = sum(e.get("cat", "").lower() in ("kernel", "cuda_kernel", "gpu_kernel", "hip_kernel")
                            and e.get("dur", 0) > 0 and bool(e.get("name")) for e in events)
                if not count and not entry["kernels"] and entry.get("target_status") == "UNVERIFIED":
                    continue
                with (trace.parent / "kernels.csv").open(encoding="utf-8") as f:
                    if not count or count != entry["kernels"] or count != len(list(csv.DictReader(f))):
                        raise ValueError(f"trace kernel count mismatch: {trace}")
        if baseline:
            # Calibration requires real observations including physical layout, not just Q shape.
            r["calibration"] = compare(baseline, result, r, measured, records)
    return rows


def compare(baseline, result, row, measured, records):
    other = read(baseline / "result.json")
    if any(other.get(k) != result[k] for k in ("backend", "workbook", "sheet")):
        return "NO_MATCHING_RUN"
    def matches(x):
        return all(row.get(k) == x.get(k) for k in ("rank", "phase", "module", "row"))
    observations = [x for x in lines(baseline / "forwards.jsonl") if matches(x)]
    captures = [x for x in lines(baseline / "captures.jsonl") if matches(x)]
    if not observations or not captures or not records:
        return "INCOMPLETE_EVIDENCE"
    if any(not s.get("replay_match", True) for s in captures + records):
        return "INCOMPLETE_EVIDENCE"
    def equivalent(a, b, keys):
        return all(k in a and k in b and a[k] == b[k] for k in keys)
    for m in measured:
        if not any(equivalent(m, x, ("round", "substep", "query_lens", "prefix_lens", "observed"))
                   for x in observations):
            return "FORWARD_DIFFERS"
    for s in records:
        candidates = [x for x in captures if equivalent(
            s, x, ("round", "substep", "target", "tensors", "arguments_sha256"))]
        if not candidates:
            return "CAPTURE_DIFFERS"
        if "host_function" in s:
            if not s["kernels_verified"] or not any(x.get("kernels_verified") for x in candidates):
                return "INCOMPLETE_EVIDENCE"
            if not any(x.get("kernels_verified") and x.get("kernels") == s["kernels"] for x in candidates):
                return "KERNEL_SEQUENCE_DIFFERS"
    return "CALIBRATED"


def _csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "case_id" not in reader.fieldnames:
            raise ValueError(f"missing CSV header: {path}")
        yield from reader


def _verify_triton(result, events):
    """Cross-check the per-launch subset and per-case totals against the group profiler."""
    traces = [(case["id"], t) for case in result["cases"] for t in case.get("traces", ())]
    if not any(t.get("triton_csv") for _, t in traces):
        if result.get("triton_summary"):
            raise ValueError("Triton summary without trace details")
        return  # earlier reports have no separate Triton detail files
    from module_results import TRITON_KEY

    root = Path(result["traces"])
    totals = defaultdict(list)
    for cid, t in traces:
        trace = Path(t["trace"])
        detail = trace.parent / "triton_kernels.csv"
        if (trace.parent.parent != root or str(detail) != t.get("triton_csv")
                or (trace.parent / "kernel_summary.csv").exists()):
            raise ValueError(f"unexpected trace layout: {trace}")
        for row in _csv_rows(detail):
            ref = events.pop((t["trace"], row["event_id"]), None)
            if (not ref or row["case_id"] != cid or row["implementation"] != "triton"
                    or any(row[k] != ref[k] for k in (
                        "case_id", "row", "round", "substep", "host_function", "logical_kernel",
                        "kernel", "device", "stream", "start_us", "duration_us", "correlation"))):
                raise ValueError(f"unexpected Triton event in {detail}")
            totals[tuple(row.get(k, "") for k in TRITON_KEY)].append(float(row["duration_us"]))
    if events:
        raise ValueError("target Triton event missing from trace details")
    path = root / "triton_summary.csv"
    if str(path) != result.get("triton_summary"):
        raise ValueError(f"missing Triton summary reference: {path}")
    for row in _csv_rows(path):
        values = totals.pop(tuple(row.get(k, "") for k in TRITON_KEY), [])
        if (not values or int(row["calls"]) != len(values)
                or not isclose(float(row["total_us"]), sum(values))
                or not isclose(float(row["mean_us"]), mean(values))):
            raise ValueError(f"Triton summary mismatch: {row['case_id']}")
    if totals:
        raise ValueError("missing use case in Triton summary")


def verify_reports(run, result):
    """Check a portable run without requiring the shared history to be mounted."""
    if result.get("check_only") or "run_id" not in result:
        return
    by_id = {r["id"]: r for r in result["cases"]}
    latencies = defaultdict(list)
    for forward in lines(run / "forwards.jsonl"):
        latencies[forward["id"]].extend(forward.get("latencies_ms", ()))
    combined = []
    targets = defaultdict(list)
    triton_events = {}
    seen = set()
    from module_profile import DSA_FIELDS
    key = ("case_id", "implementation", "host_function", "logical_kernel", "kernel", "device") + DSA_FIELDS
    for index, group in enumerate(result["groups"]):
        directory = run / f"group_{index:03d}"
        rows = list(_csv_rows(directory / "benchmark.csv"))
        if [row["case_id"] for row in rows] != [c["id"] for c in group["cases"]]:
            raise ValueError(f"unexpected benchmark cases: {directory}")
        combined.extend(rows)
        for row in rows:
            cid = row["case_id"]
            case = by_id[cid]
            if (row["run_id"] != result["run_id"] or row["status"] != case["status"]
                    or int(row["runtime_group"]) != index or row["backend"] != case["backend"]
                    or int(row["public_group"]) != case["public_group"]):
                raise ValueError(f"CSV case metadata mismatch: {cid}")
            if case["status"] == "EXECUTED":
                values = latencies[cid]
                if (not values or len(values) != int(row["samples"])
                        or len(values) != result["repeat"] * case["measured_forwards"]
                        or not isclose(float(row["mean_ms"]), mean(values))
                        or not isclose(float(row["median_ms"]), median(values))):
                    raise ValueError(f"benchmark statistics mismatch: {cid}")
        expected = {(r["case_id"], t["trace"]) for r in rows
                    for t in by_id[r["case_id"]].get("traces", ())}
        profiled = set()
        for r in _csv_rows(directory / "profile.csv"):
            origin = (r["case_id"], r["trace"])
            if origin not in expected or r["run_id"] != result["run_id"]:
                raise ValueError(f"unexpected trace in {directory}")
            if r["row_kind"] == "profiler":
                profiled.add(origin)
                continue
            event = (r["trace"], r["event_id"])
            if (r["row_kind"] != "target_kernel" or r["target_status"] not in {"VERIFIED", "PARTIAL"}
                    or event in seen or not r["event_id"] or not r["kernel"]):
                raise ValueError(f"unverified or duplicate target event: {event}")
            seen.add(event)
            if r["implementation"] == "triton":
                triton_events[event] = r
            targets[tuple(r.get(k, "") for k in key)].append(float(r["duration_us"]))
        if profiled != expected:
            raise ValueError(f"missing profiler rows: {directory}")
    if combined != list(_csv_rows(run / "benchmark_summary.csv")):
        raise ValueError("benchmark summary differs from group records")
    path = run / "kernel_summary.csv"
    if path.exists():
        if not targets:
            raise ValueError("kernel summary without attributed kernels")
        for row in _csv_rows(path):
            values = targets.pop(tuple(row.get(k, "") for k in key), [])
            if (not values or row["run_id"] != result["run_id"] or int(row["calls"]) != len(values)
                    or not isclose(float(row["total_us"]), sum(values))
                    or not isclose(float(row["mean_us"]), mean(values))):
                raise ValueError(f"kernel summary mismatch: {row['case_id']}")
    if targets:
        raise ValueError("target kernel missing from summary")
    _verify_triton(result, triton_events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    p.add_argument("--run", type=Path, help="one result directory to validate")
    p.add_argument("--replay", action="store_true", help="execute each trusted .pt in a separate GPU process")
    p.add_argument("--baseline", type=Path, help="optional matching real multi-card export")
    args = p.parse_args()
    if (args.replay or args.baseline) and not args.run:
        p.error("--replay and --baseline require --run")
    directory = args.directory.resolve()
    with (directory / "manifest.csv").open(encoding="utf-8-sig") as f:
        sheets = list(csv.DictReader(f))
    shell = shutil.which("sh")
    if not shell and Path("C:/Program Files/Git/bin/sh.exe").is_file():
        shell = "C:/Program Files/Git/bin/sh.exe"
    if not sheets or len({s["script"] for s in sheets}) != len(sheets):
        p.error("empty manifest or duplicated script")
    records = []
    public_groups = {}
    run_meta = read(args.run / "result.json") if args.run else None
    for item in sheets:
        if run_meta and any(item[k] != run_meta[k] for k in ("workbook", "sheet")):
            continue
        if run_meta and "stage" in item and run_meta.get("stage", item["stage"]) != item["stage"]:
            continue
        cfg, script = check_host(directory, item, shell)
        for case in cfg["cases"]:
            key = (item["workbook"], case["public_group"])
            origin = (item["sheet"], case["group"])
            if public_groups.setdefault(key, origin) != origin:
                raise ValueError(f"public group collision: {key}")
        sys.path.insert(0, str(script.parent))
        results = verify_run(args.run, script, args, args.baseline) if args.run else {}
        if run_meta:
            verify_reports(args.run, run_meta)
        for c in cfg["cases"]:
            if run_meta and c["id"] not in results:
                continue
            r = results.get(c["id"], {})
            sparse = c["default_backend"]
            requirements = {
                "dsa": "DSATokenToKVPool + Index-K, selected DSA kernels, HCU lightop / CUDA DeepGEMM",
                "dsv4": "DeepSeekV4TokenToKVPool + paged SWA, native dsv4 kernels",
            }
            records.append(dict(workbook=item["workbook"], sheet=cfg["sheet"], case_id=c["id"],
                module=c["module"], row=c["row"], phase=c["phase"], derived=c["derived"],
                source_group=c["group"], public_group=c["public_group"],
                default_selected=c.get("default_selected", True),
                backend=r.get("backend", c["default_backend"]),
                backend_reason=r.get("backend_reason", c["default_backend_reason"]),
                native_dependencies=requirements.get(sparse, ""),
                backend_source=c["native"].get("backend_source", {}).get("path", ""),
                history_len=c.get("history_len", ""), page_size=c.get("page_size") or "",
                native_class=c["native"].get("class_name"), source_sha256=c["native"].get("source", {}).get("sha256"),
                host="DRY_RUN_OK" if shell else "NO_SH_SYNTAX_CHECK",
                device=r.get("status", "UNSUPPORTED" if c.get("unsupported_reason") else "PENDING_DEVICE"),
                reason=r.get("reason") or c.get("unsupported_reason", ""),
                capture=r.get("capture", ""), profile=r.get("profile", ""), replay=r.get("replay", ""),
                calibration=r.get("calibration", ""), differences=" | ".join(c["differences"])))
            if run_meta:
                source = r.get("runtime", {}).get("native") or r.get("native") or {}
                records[-1].update(expected_sha256=records[-1]["source_sha256"],
                                   source_sha256=source.get("sha256", ""),
                                   source_match=source.get("match", "exact" if source else ""),
                                   kernels_verified=r.get("kernels_verified", ""),
                                   kernel_verification_reason=r.get("kernel_verification_reason", ""))
        sys.path.pop(0)
    if not records:
        p.error("no matching cases")
    dest = (args.run or directory) / "validation.csv"
    with dest.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} case records in {dest}, syntax checker: {shell}")
    print(" ".join(f"{key}={sum(x['device'] == key for x in records)}"
                   for key in sorted({x["device"] for x in records})))
    return int(any(r["device"] == "FAILED" for r in records))


if __name__ == "__main__":
    sys.exit(main())
