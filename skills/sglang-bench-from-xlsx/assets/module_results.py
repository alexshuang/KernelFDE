"""Group reports and run, workbook and global summaries for the native runner."""

from collections import defaultdict
from contextlib import contextmanager
import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from module_profile import DSA_FIELDS, PROFILE_FIELDS, TRITON_FIELDS, dsa_fields


# The first three columns identify one publication even when a package contains
# different workbooks with identically named sheets.
COMMON = (
    "run_id", "workbook", "sheet", "timestamp", "tag", "runtime_group", "public_group",
    "source_group", "case_id", "row", "module", "native_class", "phase", "rank", "pp_stage",
    "requested_backend", "backend", "observed_backend", "backend_class", "flashmla_target",
)
BENCHMARK = COMMON + (
    "device", "seed", "page_size", "batch", "q_len", "kv_len", "history_len", "dtype",
    "kv_dtype", "repeat", "measured_forwards", "samples", "mean_ms", "median_ms", "status",
    "reason", "capture", "profile", "profile_forwards", "target_status", "target_reason",
    "target_implementations", "result_dir",
) + DSA_FIELDS
PROFILE = COMMON + (
    "round", "substep", "trace", "target_status", "target_reason",
) + tuple(PROFILE_FIELDS) + DSA_FIELDS
KERNEL_KEY = ("implementation", "host_function", "logical_kernel", "kernel", "device")
KERNEL = COMMON + KERNEL_KEY + (
    "calls", "total_us", "mean_us", "profile_forwards", "active_forwards", "target_status",
) + DSA_FIELDS
TRITON_KEY = (
    "case_id", "row", "module", "phase", "backend", "batch", "q_len", "kv_len",
    "history_len", "actual_q_lens", "actual_kv_lens", "host_function", "logical_kernel",
    "kernel", "device", "implementation",
) + DSA_FIELDS
TRITON_SUMMARY = TRITON_KEY + ("calls", "total_us", "mean_us")


def _rows(path, fields):
    with path.open("r", newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        if tuple(reader.fieldnames or ()) != tuple(fields):
            raise ValueError(f"Unexpected CSV columns in {path}")
        yield from reader


def _write(path, fields, rows, *, append_run=None):
    """Atomically publish a complete CSV. An interrupted publication is retryable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                             prefix=f".{path.name}.", delete=False)
    try:
        with tmp as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            if append_run and path.exists():
                # Process historical rows incrementally without building dictionaries
                # for all the columns of each previous profiler event.
                with path.open("r", newline="", encoding="utf-8-sig") as src:
                    reader = csv.reader(src)
                    header = tuple(next(reader, ()))
                    # Older publications lack exactly the appended dispatch columns.
                    # Preserve those rows without inventing a backend for them.
                    if header != fields and header + DSA_FIELDS != fields:
                        raise ValueError(f"Unexpected CSV columns in {path}")
                    extra = [""] * (len(fields) - len(header))
                    history = csv.writer(out)
                    for old in reader:
                        if tuple(old[:3]) == append_run:
                            return
                        if len(old) != len(header):
                            raise ValueError(f"Malformed historical CSV row in {path}")
                        history.writerow(old + extra)
            writer.writerows(rows)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def _locked(root):
    """One lock across all workbook directories that contribute to this root."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".summary.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield  # Closing the descriptor releases the lock, including on exceptions.


def _target_status(result):
    traces = result.get("traces", ())
    states = {t.get("target_status", "UNVERIFIED") for t in traces}
    reasons = [t.get("target_reason") for t in traces]
    if result.get("profile_error"):
        reasons.append(result["profile_error"])
        states.add("FAILED")
    if states == {"VERIFIED"}:
        status = "VERIFIED"
    elif states & {"PARTIAL", "VERIFIED"}:
        status = "PARTIAL"
    elif result.get("profile") == "FAILED":
        status = "FAILED"
    elif not states and result.get("profile", "OFF") == "OFF":
        status = "OFF"
    else:
        status = "UNVERIFIED"
    return status, " | ".join(dict.fromkeys(filter(None, reasons)))


def _benchmark(folder, plan, index, case, result):
    runtime = result.get("runtime", {})
    latency = result.get("latency_ms", {})
    observed = runtime.get("observed", {})
    target_status, target_reason = _target_status(result)
    implementations = {impl for t in result.get("traces", ()) for impl in t.get("target_implementations", ())}
    return dict(
        run_id=plan["run_id"], timestamp=plan["timestamp"], tag=plan.get("tag"),
        workbook=plan["workbook"], sheet=plan["sheet"], runtime_group=index,
        public_group=case["public_group"], source_group=case["group"], case_id=case["id"],
        row=case["row"], module=case["module"], phase=case["phase"], rank=case.get("rank"),
        pp_stage=case.get("pp_stage"), native_class=case.get("native", {}).get("class_name"),
        requested_backend=case.get("requested_backend"), backend=case["backend"],
        observed_backend=runtime.get("backend"), backend_class=runtime.get("backend_class"),
        flashmla_target=observed.get("flashmla_target"), device=runtime.get("device"),
        seed=plan.get("seed"), page_size=runtime.get("page_size", case.get("page_size")),
        batch=case.get("batch"), q_len=case.get("q_len"), kv_len=case.get("kv_len"),
        history_len=case.get("history_len"), dtype=case.get("dtype"), kv_dtype=case.get("kv_dtype"),
        repeat=plan.get("repeat"), measured_forwards=result.get("measured_forwards"),
        samples=latency.get("samples"), mean_ms=latency.get("mean"), median_ms=latency.get("median"),
        status=result["status"], reason=result.get("reason"), capture=result.get("capture"),
        profile=result.get("profile"), profile_forwards=len(result.get("traces", ())),
        target_status=target_status, target_reason=target_reason,
        target_implementations=",".join(sorted(implementations)), result_dir=str(folder),
        **dsa_fields(case, runtime),
    )


def _profiles(benchmarks, by_id):
    for bench in benchmarks:
        common = {k: bench[k] for k in COMMON + DSA_FIELDS}
        for t in by_id[bench["case_id"]].get("traces", ()):
            if not t.get("profile_csv"):
                continue
            common.update(t.get("dispatch", {}))
            for row in _rows(Path(t["profile_csv"]), PROFILE_FIELDS):
                yield dict(common, **row, round=t["round"], substep=t["substep"],
                           trace=t["trace"], target_status=t.get("target_status", "UNVERIFIED"),
                           target_reason=t.get("target_reason"))


def write_group(folder, plan, index, cases, results):
    """The parent calls this once after all worker attempts for the group."""
    group = Path(folder) / f"group_{index:03d}"
    by_id = {r["id"]: r for r in results}
    if by_id.keys() != {c["id"] for c in cases}:
        raise ValueError(f"Case results do not match {group}")
    benchmarks = [_benchmark(folder, plan, index, c, by_id[c["id"]]) for c in cases]
    _write(group / "benchmark.csv", BENCHMARK, benchmarks)
    _write(group / "profile.csv", PROFILE, _profiles(benchmarks, by_id))
    return {name: str(group / f"{name}.csv") for name in ("benchmark", "profile")}


def _kernels(profiles, benchmarks):
    """Aggregate confirmed device events once, keeping different host functions separate."""
    stats = {}
    seen = set()
    for row in profiles:
        if row["row_kind"] != "target_kernel" or row["target_status"] not in ("VERIFIED", "PARTIAL"):
            continue
        event = (row["trace"], row["event_id"])
        if event in seen:
            continue
        duration = float(row["duration_us"])
        if not all(event) or not row["kernel"] or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid target event {event}")
        seen.add(event)
        key = (row["case_id"], *(row[k] for k in KERNEL_KEY + DSA_FIELDS))
        if key not in stats:
            bench = benchmarks[row["case_id"]]
            stats[key] = {**{k: row[k] for k in COMMON + KERNEL_KEY + DSA_FIELDS},
                          "target_status": bench["target_status"],
                          "profile_forwards": bench["profile_forwards"],
                          "calls": 0, "total_us": 0.0, "traces": set()}
        item = stats[key]
        item["calls"] += 1
        item["total_us"] += duration
        item["traces"].add(row["trace"])
    for item in stats.values():
        item["mean_us"] = item["total_us"] / item["calls"]
        item["active_forwards"] = len(item.pop("traces"))
        yield item


def write_triton_summary(directory, results):
    """Combine this run's correlated Triton events, preserving actual per-request lengths."""
    directory = Path(directory).resolve()
    stats = {}
    seen = set()
    has_details = False
    for result in results:
        for trace in result.get("traces", ()):
            if "triton_csv" not in trace:
                continue
            source = Path(trace["triton_csv"]).resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Missing Triton details: {source}")
            origin = Path(trace["trace"]).resolve()
            if not source.is_relative_to(directory) or origin.parent != source.parent:
                raise ValueError(f"Triton details outside the current trace directory: {source}")
            has_details = True
            if trace.get("target_status") not in ("VERIFIED", "PARTIAL"):
                continue
            for row in _rows(source, TRITON_FIELDS):
                if row["implementation"] != "triton":
                    continue
                if row["case_id"] != result["id"]:
                    raise ValueError(f"Triton details do not match case {result['id']} in {source}")
                event = (origin, row["event_id"])
                if event in seen:
                    continue
                duration = float(row["duration_us"])
                if not row["event_id"] or not row["kernel"] or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Invalid Triton event {event}")
                seen.add(event)
                key = tuple(row[k] for k in TRITON_KEY)
                if key not in stats:
                    stats[key] = {**dict(zip(TRITON_KEY, key)), "calls": 0, "total_us": 0.0}
                stats[key]["calls"] += 1
                stats[key]["total_us"] += duration
    if not has_details:
        return None
    for item in stats.values():
        item["mean_us"] = item["total_us"] / item["calls"]
    path = directory / "triton_summary.csv"
    _write(path, TRITON_SUMMARY, stats.values())
    return str(path)


def _report(directory, bench, kernels, append_run=None):
    bpath, kpath = directory / "benchmark_summary.csv", directory / "kernel_summary.csv"
    _write(bpath, BENCHMARK, bench, append_run=append_run)
    if kernels:
        _write(kpath, KERNEL, kernels, append_run=append_run)
    return {"benchmark_summary": str(bpath), "kernel_summary": str(kpath) if kernels else None}


def publish(folder, plan, results, public_root):
    """Only use this run's group files. Never fold previous summaries back into themselves."""
    folder, root = Path(folder), Path(public_root)
    name = plan["workbook"]
    stem = Path(name).stem
    if Path(name).name != name or stem in ("", ".", ".."):
        raise ValueError(f"Invalid workbook name {name!r}")
    workbook = root / stem
    publication = (str(plan["run_id"]), name, plan["sheet"])
    benchmarks = {}
    groups = defaultdict(list)
    for index in sorted({r["runtime_group"] for r in results}):
        group = folder / f"group_{index:03d}"
        rows = list(_rows(group / "benchmark.csv", BENCHMARK))
        if not rows or {r["case_id"] for r in rows} != {
                r["id"] for r in results if r["runtime_group"] == index}:
            raise ValueError(f"Incomplete benchmark records in {group}")
        public, = {int(r["public_group"]) for r in rows}
        groups[public].append(group)
        for row in rows:
            if ((row["run_id"], row["workbook"], row["sheet"]) != publication
                    or row["case_id"] in benchmarks):
                raise ValueError(f"Duplicate or foreign case in {group}")
            benchmarks[row["case_id"]] = row

    def profiles(dirs):
        for group in dirs:
            yield from _rows(group / "profile.csv", PROFILE)

    bench = list(benchmarks.values())
    kernels = list(_kernels(profiles(g for dirs in groups.values() for g in dirs), benchmarks))
    paths = {"run": _report(folder, bench, kernels)}
    with _locked(root):
        # A filtered run can renumber Group 5 to Group 0. Use the workbook's stable
        # group number here. Unsupported cases can also split one group at runtime.
        for public, dirs in groups.items():
            directory = workbook / f"group_{public:03d}"
            subset = [r for r in bench if int(r["public_group"]) == public]
            _write(directory / "benchmark.csv", BENCHMARK, subset, append_run=publication)
            _write(directory / "profile.csv", PROFILE, profiles(dirs), append_run=publication)
        paths["workbook"] = _report(workbook, bench, kernels, publication)
        paths["global"] = _report(root, bench, kernels, publication)
    return paths
