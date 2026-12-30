"""Run a KernelFDE round and compare Triton benchmark durations."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, DecimalException, InvalidOperation
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile


TIME_IN_SECONDS = {"s": Decimal(1), "ms": Decimal("1e-3"),
                   "us": Decimal("1e-6"), "ns": Decimal("1e-9")}
UNIT_COLUMNS = {"unit", "duration_unit", "time_unit", "triton_unit"}
METRIC_COLUMNS = {"triton", "torch", "pytorch", "reference", "speedup", "speed_up"}
METRIC_SUMMARY = re.compile(r"(?:triton|torch|pytorch|reference)_(?:min|max|mean|median|std|p\d+)")
RUN_ID = re.compile(r"[0-9a-f]{32}")
BUILD_ID = re.compile(r"[0-9a-f]{12}")
COMPARISON_RUN_ENV = "KERNELFDE_COMPARISON_RUN_ID"
CASE_ERRORS = (csv.Error, OSError, subprocess.CalledProcessError, ValueError, DecimalException)
SUMMARY_FIELDS = ("benchmark", "case", "triton", "speedup")
ROUND_SUMMARY_FIELDS = (*SUMMARY_FIELDS, "git_commit", "run_id")
HBM_BENCHMARK = "hbm_bandwidth.py"
GPU_VISIBILITY = {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"}
STATIC_EXPORT = re.compile(r"^export ([a-zA-Z_][a-zA-Z_0-9]*)=")
PROFILE_INTERNAL_EXPORTS = {"TRITON_CACHE_DIR", "TRITON_HCUTUNE", "TRITON_PRINT_AUTOTUNING", COMPARISON_RUN_ENV}
ROUND = "round.json"
RESULTS = "round-results.json"
MANIFEST = "profile-manifest.json"
PROFILE_RUN = "output/profile-run.json"
CORRECTNESS = "output/correctness.json"
SCATTER_BENCHMARK = "output/scatter-benchmark.json"
COMPILED_KERNELS = "output/compiled-kernels.json"
DISPATCH_COVERAGE = "output/dispatch-coverage.json"
DISPATCH_TABLE = re.compile(r"output/dispatch_summary(?:_trace([0-9]+)_result[0-9]+)?\.csv")
GROUPED_STAGE1 = "_fwd_grouped_kernel_stage1"
GROUPED_IR = re.compile(rf"output/(?:[A-Za-z0-9_-]+-\d+-)?{GROUPED_STAGE1}\.(ttgir|amdgcn)")
GROUPED_XCD = re.compile(rf"output/{GROUPED_STAGE1}_metrics_xcd_\d+(?:_trace(\d+)_result\d+_dispatch(\d+))?\.csv")
WIDE_V_PROFILE = "grouped-wide-v"
SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
CASE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
CONFIG_ROOT = re.compile(r"(?:[A-Za-z_]\w*/)*?configs?(?=/|$)")
CONFIG_PATH = re.compile(r"(?:[^/\\:]+/)+[^/\\:]+\.json")
COVERAGE_MODES = {"native": "native", "tune": "tuned"}


@dataclass(frozen=True)
class Measurement:
    duration: Decimal
    unit: str


def _ordered_cases(root: Path, *, all_candidates: bool) -> list[Path]:
    baseline = root / "baseline"
    candidates = root / "candidates"
    if not candidates.is_dir():
        raise ValueError(f"Missing candidates directory: {candidates}")
    if not baseline.is_dir():
        raise ValueError(f"Missing baseline directory: {baseline}")
    if not all_candidates:
        full_opts = candidates / "full_opts"
        if not full_opts.is_dir():
            raise ValueError(f"Missing default candidate: {full_opts}. Use --all-candidates to run the available candidates.")
        return [baseline, full_opts]
    variants = sorted((path for path in candidates.iterdir()
                       if path.is_dir() and not path.name.startswith(".")),
                      key=lambda path: (path.name == "full_opts", path.name))
    if not variants:
        raise ValueError(f"No candidates in {candidates}")
    return [baseline, *variants]


def _stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _snapshot(root: Path) -> dict[Path, tuple[int, int, int, int]]:
    files = {}
    for path in sorted((root / "perf_out").rglob("*")):
        if path.suffix.casefold() == ".csv" and path.is_file():
            files[path] = _stamp(path)
    return files


def _without_case_prefix(part: str, name: str) -> str:
    if part == name:
        return ""
    if part.startswith((name + "-", name + "_", name + ".")):
        return part[len(name) + 1:]
    return part


def _benchmark_name(path: Path, root: Path) -> str:
    relative = path.relative_to(root / "perf_out")
    parts = (*relative.parts[:-1], relative.stem)
    return "/".join(filter(None, (_without_case_prefix(part, root.stem) for part in parts))) or "benchmark"


def _workload_value(value: str, root: Path) -> str:
    value = value.strip().replace("\\", "/")
    prefix = root.as_posix() + "/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    return "/".join(filter(None, (_without_case_prefix(part, root.stem) for part in value.split("/"))))


def _column(name: str) -> str:
    return re.sub(r"[\s-]+", "_", name.strip().casefold())


def _unit(value: str) -> str:
    return value.strip().casefold().replace("μ", "u").replace("µ", "u")


def _read_measurements(paths: list[Path], root: Path) -> dict:
    measurements = {}
    benchmark_files = {}
    for path in paths:
        benchmark = _benchmark_name(path, root)
        if benchmark in benchmark_files:
            raise ValueError(f"Ambiguous benchmark paths: {benchmark_files[benchmark]} and {path}")
        benchmark_files[benchmark] = path
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream, strict=True)
            columns = [_column(name) for name in next(reader, [])]
            if "triton" not in columns or len(set(columns)) != len(columns):
                raise ValueError(f"Expected a unique triton column and unique headers: {path}")
            indices = [(name, index) for index, name in enumerate(columns)
                       if name not in METRIC_COLUMNS | UNIT_COLUMNS and not METRIC_SUMMARY.fullmatch(name)]
            units = [index for index, name in enumerate(columns) if name in UNIT_COLUMNS]
            duration_column = columns.index("triton")
            occurrences = {}
            for row in reader:
                if not row:
                    continue
                location = f"{path}:{reader.line_num}"
                if len(row) != len(columns):
                    raise ValueError(f"Malformed benchmark row: {location}")
                try:
                    duration = Decimal(row[duration_column].strip())
                except InvalidOperation as error:
                    raise ValueError(f"Invalid triton duration: {location}") from error
                if not duration.is_finite() or duration <= 0:
                    raise ValueError(f"Expected a positive finite triton duration: {location}")
                observed_units = {_unit(row[index]) for index in units if row[index].strip()}
                if len(observed_units) > 1:
                    raise ValueError(f"Conflicting benchmark units: {location}")
                workload = tuple(sorted((name, _workload_value(row[index], root)) for name, index in indices))
                occurrence = occurrences.get(workload, 0) + 1
                occurrences[workload] = occurrence
                measurements[benchmark, workload, occurrence] = Measurement(duration, next(iter(observed_units), ""))
            if not occurrences:
                raise ValueError(f"No triton duration rows: {path}")
    return measurements


def _profile(root: Path, *, bench_only: bool = False, comparison_run: str | None = None,
             benchmark_files: list[Path] | None = None, benchmark_stage: bool = False) -> dict:
    print(f"\n=== {root.name} ===", file=sys.stderr, flush=True)
    if not (root / "prof.sh").is_file():
        raise ValueError(f"Missing profiling entry: {root / 'prof.sh'}")
    before = _snapshot(root)
    environment = dict(os.environ)
    environment.pop(COMPARISON_RUN_ENV, None)
    if comparison_run is not None:
        environment[COMPARISON_RUN_ENV] = comparison_run
    command = ["bash", "prof.sh"]
    if benchmark_stage:
        command.append("--benchmark")
    elif bench_only:
        command.append("--bench-only")
    subprocess.run(command, cwd=root, check=True, env=environment,
                   stdout=sys.stderr, stderr=subprocess.STDOUT)
    fresh = [path for path, stamp in _snapshot(root).items() if before.get(path) != stamp]
    if not fresh:
        raise ValueError(f"Profile produced no fresh benchmark CSV files: {root / 'perf_out'}")
    measurements = _read_measurements(fresh, root)
    if benchmark_files is not None:
        benchmark_files.extend(fresh)
    return measurements


def _speedup(before: Measurement, after: Measurement) -> Decimal:
    if before.unit == after.unit:
        return before.duration / after.duration
    if before.unit not in TIME_IN_SECONDS or after.unit not in TIME_IN_SECONDS:
        raise ValueError(f"Incompatible benchmark units: {before.unit!r} and {after.unit!r}")
    return (before.duration * TIME_IN_SECONDS[before.unit]
            / (after.duration * TIME_IN_SECONDS[after.unit]))


def _summary_rows(case: str, baseline: dict | None, measured: dict) -> list[dict[str, str]]:
    if baseline is not None and baseline.keys() != measured.keys():
        missing = sorted(baseline.keys() - measured.keys())
        extra = sorted(measured.keys() - baseline.keys())
        raise ValueError(f"Benchmark rows differ for {case}. Missing: {missing}. Extra: {extra}")
    counts = Counter(key[0] for key in measured)
    indices = Counter()
    rows = []
    for key in sorted(measured):
        benchmark = key[0]
        indices[benchmark] += 1
        label = f"{benchmark}#{indices[benchmark]}" if counts[benchmark] > 1 else benchmark
        value = measured[key]
        speedup = format(_speedup(baseline[key], value), ".12g") if baseline is not None else ""
        rows.append({"benchmark": label, "case": case, "triton": str(value.duration), "speedup": speedup})
    return rows


def _failed_row(case: str, error: Exception) -> dict[str, str]:
    print(f"{case}: {error}", file=sys.stderr, flush=True)
    return {"benchmark": "", "case": case, "triton": "", "speedup": ""}


def _print_summary(rows: list[dict], fields: tuple[str, ...] = SUMMARY_FIELDS) -> None:
    print(" | ".join(fields), flush=True)
    for row in rows:
        print(" | ".join(row[field] or "-" for field in fields), flush=True)


def _save_summary(candidates: Path, rows: list[dict], fields: tuple[str, ...] = SUMMARY_FIELDS) -> Path:
    stamp = datetime.now().strftime("%Y%m%d%H%M%S-%f")
    destination = candidates / f"optimize_summary_{stamp}.csv"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", prefix=".optimize-summary-",
                                     dir=candidates, delete=False) as stream:
        staged = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
    return destination


def _json_object(path: Path) -> dict:
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def _optional_stamp(path: Path) -> tuple[int, int, int, int] | None:
    try:
        return _stamp(path)
    except FileNotFoundError:
        return None


def _baseline_previous_run(path: Path) -> tuple[tuple[int, int, int, int] | None, object]:
    stamp = _optional_stamp(path)
    if stamp is None:
        return None, None
    try:
        previous_id = _json_object(path).get("run_id")
    except (OSError, ValueError):
        previous_id = None
    return stamp, previous_id


def _fresh_baseline_run(path: Path, previous: tuple[tuple[int, int, int, int] | None, object],
                        *, label: str = "same-round baseline") -> dict:
    last_stamp, last_id = previous
    try:
        current_stamp = _stamp(path)
    except FileNotFoundError:
        current_stamp = None
    if current_stamp is None or current_stamp == last_stamp:
        raise ValueError(f"Profile produced no fresh {label} metadata: {path}")
    record = _json_object(path)
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError(f"Invalid {label} run ID: {run_id!r}")
    if run_id == last_id:
        raise ValueError(f"Profile reused the previous {label} run ID: {run_id}")
    return record


def _candidate_name(name: object) -> bool:
    return isinstance(name, str) and CASE_NAME.fullmatch(name) is not None and name not in {
        "baseline", "final", "full_opts",
    }


def _manual_commit(name: str, manual: object) -> str:
    if not isinstance(manual, dict) or manual.get("name") != name or manual.get("mode") not in ("native", "tune"):
        raise ValueError(f"Invalid manual candidate metadata: {name}")
    commits = manual.get("commits")
    source = manual.get("source_commit")
    if (not isinstance(source, str) or not GIT_SHA.fullmatch(source) or not isinstance(commits, list) or not commits
            or any(not isinstance(commit, dict) or not isinstance(commit.get("sha"), str) or not GIT_SHA.fullmatch(commit["sha"])
                   or not isinstance(commit.get("message"), str) for commit in commits)):
        raise ValueError(f"Invalid manual candidate commit history: {name}")
    return commits[-1]["sha"]


def _read_phase(root: Path) -> dict:
    plan = _json_object(_evidence_file(root, ROUND))
    phase = plan.get("phase")
    round_id = plan.get("round_id")
    names = plan.get("candidates")
    if plan.get("schema_version") != 1 or phase not in ("round", "candidates", "final"):
        raise ValueError(f"Invalid optimization phase: {root / ROUND}")
    if not isinstance(round_id, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*-[0-9]{14}", round_id):
        raise ValueError("Invalid optimization round ID")
    if (not isinstance(names, list) or (phase != "final" and not names) or
            any(not _candidate_name(name) for name in names) or len(names) != len(set(names))):
        raise ValueError("Invalid or duplicated phase candidate names")
    if plan.get("checker") not in (None, ["python", "correctness_check.py"]):
        raise ValueError("Expected the packaged correctness_check.py command")
    modes = plan.get("case_modes")
    if modes is not None or phase == "round":
        if not isinstance(modes, dict) or modes.keys() != _phase_paths(plan).keys() or any(
            mode not in ("native", "tune") for mode in modes.values()
        ):
            raise ValueError("Phase descriptor needs a replay mode per case")
        expected = ("final", "tune") if phase == "final" else ("baseline", "native")
        if modes[expected[0]] != expected[1]:
            raise ValueError(f"Expected replay mode {expected[1]} for {expected[0]}")
    integration = plan.get("integration")
    if integration is not None:
        control = integration.get("control") if isinstance(integration, dict) else None
        if (phase != "round" or control not in names or modes[control] != "native"
                or not SHA256.fullmatch(str(integration.get("seed_build_sha256")))):
            raise ValueError("Invalid native integration control")
    if "profile_baseline" in plan and (phase != "round" or type(plan["profile_baseline"]) is not bool):
        raise ValueError("Invalid baseline profiling option")
    if "profile_level" in plan and (
        phase != "round" or type(plan["profile_level"]) is not int or plan["profile_level"] not in (1, 2, 3)
    ):
        raise ValueError("Invalid default profiling level")
    variants = plan.get("profile_variants", {})
    if (not isinstance(variants, dict) or variants.keys() - set(names)
            or any(recipe != WIDE_V_PROFILE for recipe in variants.values())):
        raise ValueError("Invalid candidate profiling variants")
    manual = plan.get("manual_candidates", {})
    if not isinstance(manual, dict) or manual.keys() - set(names) or (manual and phase != "round"):
        raise ValueError("Invalid manual candidates in round descriptor")
    for name, metadata in manual.items():
        head = _manual_commit(name, metadata)
        if (any(not isinstance(plan.get(key), dict) or plan[key].get(name) != head
                for key in ("case_commits", "proposal_commits")) or modes[name] != metadata["mode"]):
            raise ValueError(f"Round descriptor does not match manual candidate {name}")
    replays = plan.get("manual_replays", {})
    if (not isinstance(replays, dict) or replays.keys() - set(names) or replays.keys() & manual.keys()
            or (replays and (phase != "round" or not isinstance(plan.get("carried_from"), dict)))
            or any(not GIT_SHA.fullmatch(str(commit)) or plan["carried_from"].get(name) != commit
                   for name, commit in replays.items())):
        raise ValueError("Invalid manual configuration replays in round descriptor")
    return plan


def _phase_paths(plan: dict) -> dict[str, str]:
    if plan["phase"] == "final":
        return {"final": "final"}
    return {"baseline": "baseline", **{name: f"candidates/{name}" for name in plan["candidates"]}}


def _evidence_file(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if (path.is_absolute() or path.as_posix() != relative or not path.parts
            or any(part == ".." or ":" in part or "\\" in part for part in path.parts)):
        raise ValueError(f"Invalid evidence path: {relative}")
    for part in path.parts:
        root /= part
        info = root.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"Evidence cannot follow a link: {relative}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular evidence file: {relative}")
    return root


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, record: dict) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def _checked_correctness(root: Path, run: dict, files: dict) -> str:
    try:
        record = _json_object(_evidence_file(root, CORRECTNESS))
        if record.get("status") not in ("passed", "failed") or any(
            record.get(key) != run.get(key) for key in ("run_id", "build_sha256", "pt_sha256")
        ):
            raise ValueError("Correctness result does not match this run, build and PT")
        evidence = record.get("evidence")
        if not isinstance(evidence, str) or not evidence.startswith("output/") or evidence == CORRECTNESS:
            raise ValueError("Correctness result needs an evidence file under output/")
        for name in (CORRECTNESS, evidence):
            files[name] = _file_digest(_evidence_file(root, name))
    except (OSError, ValueError):
        return "unverified"
    return record["status"]


def _verify_profile(root: Path, manifest_sha: str) -> tuple[dict, dict]:
    manifest = _json_object(_evidence_file(root, MANIFEST))
    run = _json_object(_evidence_file(root, PROFILE_RUN))
    if (manifest.get("schema_version") != 1 or run.get("schema_version") != 1
            or not RUN_ID.fullmatch(str(run.get("run_id")))
            or run.get("manifest_sha256") != manifest_sha):
        raise ValueError("Profiling run does not match its workspace manifest")
    for key in ("build_sha256", "build_id", "pt_sha256", "code_sha256", "operator", "entry", "proposal_id"):
        if run.get(key) != manifest.get(key):
            raise ValueError(f"Profiling run does not match manifest {key}")
    comparison = manifest.get("comparison_run_id")
    compared_run = run.get("comparison_run_id")
    if comparison == "same-round":
        if compared_run is not None and (not RUN_ID.fullmatch(str(compared_run)) or compared_run == run["run_id"]):
            raise ValueError("Invalid same-round comparison run ID")
    elif compared_run != comparison:
        raise ValueError("Profiling comparison does not match the workspace manifest")
    if any(not isinstance(run.get(key), str) or not run[key] for key in ("operator", "entry")):
        raise ValueError("Profiling run is missing the operator entry")
    if not all(SHA256.fullmatch(str(run.get(key))) for key in ("build_sha256", "pt_sha256", "code_sha256")):
        raise ValueError("Profiling run is missing full code, build or PT digests")
    environment = run.get("environment")
    if not isinstance(environment, dict) or any(
        not isinstance(environment.get(key), dict) or not environment[key] for key in ("device", "runtime")
    ):
        raise ValueError("Profiling run is missing device and runtime identity")
    return manifest, run


def _recorded_configs(run: dict, *, required: bool = False) -> dict[str, str]:
    entries = run.get("effective_configs")
    if not required and entries is None:
        return {}
    if not isinstance(entries, list) or (required and not entries):
        raise ValueError("Profiling run did not record the effective configurations")
    configs = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid recorded configuration")
        name, digest = entry.get("path"), entry.get("sha256")
        if (not isinstance(name, str) or not name.startswith(("output/configs/", "output/config/")) or not name.endswith(".json")
                or not SHA256.fullmatch(str(digest)) or name in configs):
            raise ValueError("Invalid recorded configuration path or digest")
        configs[name] = digest
    if len({path.split("/")[1] for path in configs}) > 1:
        raise ValueError("Conflicting configuration directories in profiling run")
    return configs


def _manifest_configs(manifest: dict, *, required: bool = True) -> dict[str, str]:
    files = manifest.get("required_files")
    directory = manifest.get("fixed_config_dir")
    if not isinstance(files, list) or ((required or directory is not None)
                                       and (not isinstance(directory, str) or not CONFIG_ROOT.fullmatch(directory))):
        raise ValueError("Native case is missing its sealed configuration inventory")
    inventory = {}
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("Invalid manifest file inventory")
        path = item["path"]
        folder = CONFIG_ROOT.match(path)
        if not folder:
            continue
        digest = item.get("sha256")
        if (folder.group() != directory or not CONFIG_PATH.fullmatch(path)
                or not SHA256.fullmatch(str(digest)) or path in inventory
                or item.get("role") != "runtime"):
            raise ValueError(f"Native configuration differs from the sealed inventory: {path}")
        inventory[path] = digest
    if required and not inventory:
        raise ValueError("Candidate has no sealed configuration files")
    return inventory


def _sealed_config_inventory(root: Path, manifest: dict, *, required: bool = True) -> dict[str, str]:
    inventory = _manifest_configs(manifest, required=required)
    for path, digest in inventory.items():
        if _file_digest(_evidence_file(root, path)) != digest:
            raise ValueError(f"Native configuration differs from the sealed inventory: {path}")
    return inventory


def _verify_native_check(root: Path | None, run: dict, inventory: dict[str, str], check: object) -> None:
    """Verify the author's native config witness against the measured device."""
    device = run["environment"]["device"]
    if not isinstance(check, dict) or check.get("device") != device:
        raise ValueError("Native config check is missing or targets a different device")
    arch, units = device.get("arch"), device.get("compute_units")
    if not isinstance(arch, str) or not re.fullmatch(r"gfx[0-9a-f]+", arch) or type(units) is not int or units <= 0:
        raise ValueError("Native config check requires the measured HIP architecture and compute-unit count")
    label = f"{arch}_cu{units}"
    hits = check.get("hits")
    if not isinstance(hits, list) or not hits:
        raise ValueError("Native config check has no matched keys")
    documents = {}
    for hit in hits:
        if not isinstance(hit, dict) or any(not isinstance(hit.get(field), str) or not hit[field]
                                            for field in ("kernel", "key", "path", "sha256")):
            raise ValueError("Invalid native config match")
        kernel, key, path = (hit[field] for field in ("kernel", "key", "path"))
        if (inventory.get(path) != hit["sha256"] or hit.get("device", label) != label
                or PurePosixPath(path).name != f"{kernel}-device={label}.json"):
            raise ValueError(f"Native config match is not bound to the sealed file: {path}")
        options = hit.get("options")
        if options is not None and (not isinstance(options, dict) or not options
                                    or any(type(value) is not int for value in options.values())):
            raise ValueError(f"Invalid native options for {key!r} in {path}")
        if root is not None:
            if path not in documents:
                documents[path] = _json_object(_evidence_file(root, path)).get("config")
            config = documents[path]
            if not isinstance(config, dict) or not isinstance(config.get(key), dict) or not config[key]:
                raise ValueError(f"Native preflight key {key!r} is missing from {path}")
            if options is not None and options != config[key]:
                raise ValueError(f"Native preflight options for {key!r} differ from {path}")


def _dispatch_count(root: Path, run_id: str, files: dict) -> int | None:
    if DISPATCH_COVERAGE not in files:
        return None
    coverage = _json_object(_evidence_file(root, DISPATCH_COVERAGE))
    if (coverage.get("schema_version") != 1 or coverage.get("mode") != "all" or coverage.get("kernels") != []
            or coverage.get("run_id") != run_id):
        return None
    summaries = coverage.get("dispatch_summaries")
    traces = coverage.get("trace_paths")
    available = {name for name in files if DISPATCH_TABLE.fullmatch(name)}
    if (not isinstance(summaries, list) or not isinstance(traces, list) or not summaries
            or not all(isinstance(path, str) for path in [*summaries, *traces])
            or not all(path.startswith("output/") and path.endswith(".perf") for path in traces)
            or set(summaries) != available or len(summaries) != len(traces) or len(traces) != len(set(traces))
            or len(summaries) != len(available)):
        return None
    # Each trace needs its own complete timing table. Multiple exports for one
    # trace are ambiguous because dispatch IDs are local to the trace.
    if len(summaries) > 1:
        trace_indices = {DISPATCH_TABLE.fullmatch(path)[1] for path in summaries}
        if trace_indices != {str(index) for index in range(1, len(traces) + 1)}:
            return None

    count = 0
    for path in summaries:
        with _evidence_file(root, path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            columns = [_column(value) for value in next(reader, [])]
            if not {"dispatch_id", "kernel"} <= set(columns) or len(columns) != len(set(columns)):
                return None
            dispatch_idx, kernel_idx = columns.index("dispatch_id"), columns.index("kernel")
            dispatches = {}
            for row in reader:
                if not row:
                    continue
                if len(row) != len(columns):
                    return None
                dispatch, kernel = row[dispatch_idx].strip(), row[kernel_idx].strip()
                if not dispatch.isdecimal() or not kernel or dispatches.setdefault(dispatch, kernel) != kernel:
                    return None
            if not dispatches:
                return None
            count += len(dispatches)
    return count


def _execution_mode(root: Path, run: dict, *, benchmark_round: bool) -> str:
    if benchmark_round:
        extra = run["environment"].get("extra")
        mode = extra.get("tuning_mode") if isinstance(extra, dict) else None
    else:
        coverage = _json_object(_evidence_file(root, DISPATCH_COVERAGE))
        mode = coverage.get("tuning_mode") if coverage.get("schema_version") == 1 and (
            coverage.get("run_id") == run["run_id"]
        ) else None
    if mode not in ("native", "tuned"):
        raise ValueError("Run did not record its actual execution mode")
    return mode


def _grouped_v_dispatches(root: Path, files: dict) -> dict:
    """Match the two same-symbol dispatches to their flag producer/consumer IR."""
    source = _evidence_file(root, "decode_attention.py").read_text(encoding="utf-8").splitlines()
    variants = {}
    for role, operation in (("wide", "tl.store"), ("residual", "tl.load")):
        lines = {number for number, line in enumerate(source, 1) if f"{operation}(V_Scatter_Flags +" in line}
        paths = []
        for path in files:
            if not path.endswith(".ttgir"):
                continue
            ir = _evidence_file(root, path).read_text(encoding="utf-8")
            locations = {int(line) for line in re.findall(r'loc\("[^"\n]*decode_attention\.py":(\d+):\d+\)', ir)}
            if lines.intersection(locations):
                paths.append(path)
        if len(paths) != 1:
            return {"status": "unresolved", "reason": f"Could not identify the {role} flag operation in TTGIR"}
        (ttgir,) = paths
        asm_path = ttgir.removesuffix(".ttgir") + ".amdgcn"
        if asm_path not in files:
            return {"status": "unresolved", "reason": f"Missing AMDGCN for {role}"}
        asm = _evidence_file(root, asm_path).read_text(encoding="utf-8")
        variants[role] = {
            "ttgir": ttgir, "amdgcn": asm_path,
            "buffer_load_ubyte": len(re.findall(r"(?m)^\s*buffer_load_ubyte\b", asm)),
            "ds_write_b8": len(re.findall(r"(?m)^\s*ds_write_b8\b", asm)),
        }
    if variants["wide"]["ttgir"] == variants["residual"]["ttgir"]:
        return {"status": "unresolved", "reason": "Both flag operations matched the same TTGIR"}

    traces = {}
    for path in sorted(files):
        table = DISPATCH_TABLE.fullmatch(path)
        if table is None:
            continue
        with _evidence_file(root, path).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        observed = {int(row["Dispatch id"]): row["Duration [ms]"] for row in rows
                    if row.get("Kernel") == GROUPED_STAGE1 and row.get("Dispatch id", "").isdecimal()}
        if len(observed) != 2:
            return {"status": "unresolved", "reason": f"Expected two grouped stage 1 dispatches in {path}"}
        trace = table[1] or "1"
        entries = []
        for role, (dispatch, duration) in zip(variants, sorted(observed.items())):
            metrics = {}
            for candidate in sorted(files):
                match = GROUPED_XCD.fullmatch(candidate)
                if match is not None and match[1] == trace and int(match[2]) == dispatch:
                    with _evidence_file(root, candidate).open(encoding="utf-8-sig", newline="") as stream:
                        metrics[candidate] = {row[0]: {"unit": row[1], "value": row[2]} for row in csv.reader(stream)
                                              if len(row) >= 3 and row[0].strip().lower() in {
                            "vgpr per wave", "vgpr spill count per wave", "lds size", "thread group limit lds",
                            "achieved active waves per cu",
                        }}
            entries.append({"role": role, "dispatch_id": dispatch, "duration_ms": duration,
                            "metrics": metrics, **variants[role]})
        traces[path] = entries
    if not traces:
        return {"status": "unresolved", "reason": "Missing grouped dispatch tables"}
    return {"status": "observed", "traces": traces}


def _validate_optional_profile(root: Path, run: dict, profile: dict) -> dict:
    files = profile.get("files")
    if (profile.get("run_id") != run["run_id"] or not isinstance(files, dict) or DISPATCH_COVERAGE not in files
            or _execution_mode(root, run, benchmark_round=False) != _execution_mode(root, run, benchmark_round=True)):
        raise ValueError("Profiling evidence does not match the benchmark run and mode")
    recipe = profile.get("variant_recipe")
    if recipe not in (None, WIDE_V_PROFILE):
        raise ValueError("Unknown optional profiling variant")
    for path, digest in files.items():
        summary = path in (DISPATCH_COVERAGE, COMPILED_KERNELS) or DISPATCH_TABLE.fullmatch(path)
        variant_file = recipe == WIDE_V_PROFILE and (GROUPED_IR.fullmatch(path) or GROUPED_XCD.fullmatch(path))
        if (not (summary or variant_file)
                or not SHA256.fullmatch(str(digest)) or _file_digest(_evidence_file(root, path)) != digest):
            raise ValueError(f"Profiling evidence has changed: {path}")
    if recipe == WIDE_V_PROFILE and profile.get("variants") != _grouped_v_dispatches(root, files):
        raise ValueError("Grouped profiling variants do not match the recorded IR and dispatches")
    return files


def _case_evidence(root: Path, result: dict, *, expected_mode: str | None,
                   native_check: object = None, final: bool = False, benchmark_round: bool = False,
                   verify_config_files: bool = True, manual: dict | None = None,
                   manual_replay: str | None = None) -> dict:
    if expected_mode not in COVERAGE_MODES:
        raise ValueError("Missing build-time replay mode for this case")
    files = result.get("files")
    benchmarks = result.get("benchmark_files")
    if not isinstance(files, dict) or not {MANIFEST, PROFILE_RUN} <= files.keys() or not (
        isinstance(benchmarks, list) and benchmarks and all(
            isinstance(path, str) and path.startswith("perf_out/") and path.endswith(".csv") and path in files
            for path in benchmarks
        )
    ):
        raise ValueError("Missing manifest, run or benchmark evidence")
    for relative, digest in files.items():
        if relative != MANIFEST and not relative.startswith(("output/", "perf_out/")):
            raise ValueError(f"Unexpected case evidence path: {relative}")
        if not SHA256.fullmatch(str(digest)) or _file_digest(_evidence_file(root, relative)) != digest:
            raise ValueError(f"Evidence has changed: {relative}")
    manifest, run = _verify_profile(root, files[MANIFEST])
    if manifest.get("manual") != manual or manifest.get("manual_replay") != manual_replay:
        raise ValueError("Manual candidate provenance does not match the round descriptor")
    if run["run_id"] != result.get("run_id") or result.get("mode", expected_mode) != expected_mode:
        raise ValueError("Evidence does not match the recorded run ID")
    if expected_mode == "tune" and any(
        files.get(path) != digest for path, digest in _recorded_configs(run, required=True).items()
    ):
        raise ValueError("Exported autotune winners differ from the profiling run")
    actual_mode = _execution_mode(root, run, benchmark_round=benchmark_round)
    if actual_mode != COVERAGE_MODES[expected_mode]:
        raise ValueError(f"Benchmark run did not use the requested {expected_mode} mode")
    if not benchmark_round and DISPATCH_COVERAGE not in files:
        raise ValueError("Profiling did not record its actual execution mode")

    inventory = {}
    if not final:
        required = expected_mode == "native" or (manual is None and manual_replay is None)
        if verify_config_files:
            inventory = _sealed_config_inventory(root, manifest, required=required)
        else:
            inventory = _manifest_configs(manifest, required=required)
    if expected_mode == "native":
        _verify_native_check(root if verify_config_files else None, run, inventory, native_check)
    if final and manifest.get("fixed_config_dir") is not None:
        raise ValueError("Tuned final must omit the managed Phase 1 configuration snapshot")

    verified_files = dict(files)
    correctness = _checked_correctness(root, run, verified_files)
    measurements = _read_measurements([_evidence_file(root, path) for path in benchmarks], root)
    profiling = result.get("profiling") if benchmark_round else None
    prof_files = files
    if benchmark_round:
        if not isinstance(profiling, dict) or profiling.get("status") not in ("success", "failed", "not-requested"):
            raise ValueError("Missing recorded profiling status")
        prof_files = {}
        if profiling["status"] == "success":
            try:
                prof_files = _validate_optional_profile(root, run, profiling)
            except CASE_ERRORS as error:
                profiling = {"status": "invalid", "error": str(error)}
    try:
        dispatch_count = _dispatch_count(root, run["run_id"], prof_files)
    except (OSError, ValueError, csv.Error):
        dispatch_count = None
    record = dict(result, files=verified_files, correctness=correctness)
    if benchmark_round:
        record["profiling"] = profiling
    return {"record": record, "manifest": manifest, "run": run,
            "correctness": correctness, "measurements": measurements, "config_inventory": inventory,
            "mode": expected_mode, "dispatch_count": dispatch_count,
            "native_config_hits": native_check["hits"] if expected_mode == "native" else []}


def _load_phase_results(root: Path) -> tuple[dict, dict, dict]:
    plan = _read_phase(root)
    results = _json_object(_evidence_file(root, RESULTS))
    if any(results.get(key) != plan[key] for key in ("schema_version", "phase", "round_id")) or (
        results.get("descriptor_sha256") != _file_digest(root / ROUND)
    ):
        raise ValueError("Run results do not match the phase descriptor")
    paths = _phase_paths(plan)
    cases = results.get("cases")
    if not isinstance(cases, dict) or cases.keys() != paths.keys():
        raise ValueError("Run results do not cover the expected phase cases")
    verified = {}
    commits = plan.get("case_commits")
    modes = plan.get("case_modes") or {}
    if modes and (not isinstance(commits, dict) or commits.keys() != paths.keys()):
        raise ValueError("Phase descriptor does not identify every case commit")
    benchmark_round = plan["phase"] == "round"
    if benchmark_round:
        summary = results.get("summary_csv")
        if (not isinstance(summary, str) or not re.fullmatch(r"candidates/optimize_summary_[^/]+\.csv", summary)
                or results.get("summary_sha256") != _file_digest(_evidence_file(root, summary))):
            raise ValueError("Round benchmark summary does not match the recorded CSV")
        baseline = cases.get("baseline")
        if (not isinstance(baseline, dict) or results.get("baseline_git_commit") != commits["baseline"]
                or results.get("baseline_run_id") != baseline.get("run_id")):
            raise ValueError("Round results do not match the recorded baseline identity")
    checks = plan.get("config_checks", {})
    if not isinstance(checks, dict):
        raise ValueError("Invalid build-time native config checks")
    for name, relative in paths.items():
        case = cases[name]
        if not isinstance(case, dict) or case.get("status") not in ("success", "failed"):
            raise ValueError(f"Invalid case result: {name}")
        if case["status"] == "success":
            try:
                evidence = _case_evidence(root / relative, case,
                                          expected_mode=modes.get(name), native_check=checks.get(name),
                                          final=plan["phase"] == "final", benchmark_round=benchmark_round,
                                          manual=plan.get("manual_candidates", {}).get(name),
                                          manual_replay=plan.get("manual_replays", {}).get(name))
                if (not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", str(commits[name]))
                        or evidence["manifest"].get("git_commit") != commits[name]
                        or (benchmark_round and case.get("git_commit") != commits[name])):
                    raise ValueError("Profiling result belongs to a different case commit")
            except CASE_ERRORS as error:
                cases[name] = dict(case, status="invalid", error=str(error))
            else:
                verified[name] = evidence
                cases[name] = evidence["record"]
    return plan, results, verified


def load_round_results(root: Path) -> dict:
    """Verify a phase return against the descriptor and its stamped evidence."""
    plan, results, verified = _load_phase_results(root)
    if "integration" in plan:
        results["integration_validation"] = _integration_validation(plan, verified)
    return results


def copy_baseline_comparison(phase1_root: Path, destination: Path) -> None:
    """Copy the native baseline evidence used to compare a tuned final."""
    plan, _, verified = _load_phase_results(phase1_root)
    baseline = verified.get("baseline")
    if plan["phase"] != "candidates" or baseline is None or baseline["correctness"] != "passed":
        raise ValueError("A correct and verified native baseline is required for the final comparison")
    destination.mkdir(parents=True, exist_ok=False)
    for relative in (*baseline["record"]["files"], *baseline["config_inventory"]):
        target = destination / "baseline" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_evidence_file(phase1_root / "baseline", relative), target)
    _write_json(destination / RESULTS, {"schema_version": 1, "round_id": plan["round_id"],
                                         "phase": "candidates", "cases": {"baseline": baseline["record"]},
                                         "config_check": plan["config_checks"]["baseline"]})


def _comparison_record(root: Path, round_id: str) -> tuple[dict, dict]:
    results = _json_object(_evidence_file(root, f"comparison/{RESULTS}"))
    if results.get("schema_version") != 1 or results.get("phase") != "candidates" or results.get("round_id") != round_id:
        raise ValueError("Final comparison comes from a different optimization round")
    cases = results.get("cases")
    baseline = cases.get("baseline") if isinstance(cases, dict) else None
    if not isinstance(baseline, dict) or baseline.get("status") != "success":
        raise ValueError("Final comparison is missing successful baseline evidence")
    return results, baseline


def _comparison_baseline(root: Path, round_id: str) -> dict:
    results, baseline = _comparison_record(root, round_id)
    return _case_evidence(root / "comparison/baseline", baseline, expected_mode="native",
                          native_check=results.get("config_check"))


def _decision(status: str, reasons: list[str], **evidence) -> dict:
    return {"status": status, "eligible": status == "accepted", "reasons": reasons, **evidence}


def _same_replay(before: dict, after: dict) -> bool:
    return after.get("comparison_run_id") == before["run_id"] and all(
        before[key] == after[key] for key in ("operator", "entry", "pt_sha256")
    ) and all(before["environment"][key] == after["environment"][key] for key in ("device", "runtime"))


def _timing_comparison(baseline: dict, measured: dict) -> tuple[list[dict], list[Decimal]]:
    if not baseline or baseline.keys() != measured.keys():
        raise ValueError("Benchmark workloads do not match")
    rows = []
    ratios = []
    for key in sorted(baseline):
        original, candidate = baseline[key], measured[key]
        ratio = _speedup(candidate, original)
        if not ratio.is_finite() or ratio <= 0:
            raise ValueError("Benchmark latency ratio is out of range")
        benchmark, workload, occurrence = key
        rows.append({"benchmark": benchmark, "workload": dict(workload), "occurrence": occurrence,
                     "baseline": str(original.duration), "baseline_unit": original.unit,
                     "candidate": str(candidate.duration), "candidate_unit": candidate.unit,
                     "latency_change_percent": str((ratio - 1) * 100)})
        ratios.append(ratio)
    return rows, ratios


def _compare_cases(before: dict, after: dict, *, final: bool, positive_only: bool = False) -> dict:
    if "failed" in (before["correctness"], after["correctness"]):
        return _decision("rejected", ["Numerical correctness check failed"])
    if before["correctness"] != "passed" or after["correctness"] != "passed":
        return _decision("pending", ["Missing passing same-run numerical correctness evidence"])
    old, new = before["run"], after["run"]
    if not _same_replay(old, new):
        return _decision("pending", ["Comparison run, operator, PT, device or runtime does not match"])
    manual = after["manifest"].get("manual") or after["manifest"].get("manual_replay")
    if not final:
        if after["manifest"].get("parent_manifest_sha256") != old.get("manifest_sha256"):
            return _decision("pending", ["Candidate is not bound to the compared baseline manifest"])
        if before["config_inventory"] != after["config_inventory"] and not manual:
            return _decision("pending", ["Sealed baseline and candidate configuration inventories do not match"])
    try:
        rows, ratios = _timing_comparison(before["measurements"], after["measurements"])
        score = (-sum(ratio.ln() for ratio in ratios) / len(ratios)).exp()
    except (ValueError, DecimalException) as error:
        return _decision("pending", [str(error)])
    old_count, new_count = before["dispatch_count"], after["dispatch_count"]
    evidence = {"comparison_run_id": old["run_id"], "run_id": new["run_id"], "benchmark": rows,
                "dispatch_counts": {"baseline": old_count, "candidate": new_count},
                "comparison_mode": before["mode"], "mode": after["mode"], "score": str(score),
                "baseline_git_commit": before["manifest"].get("git_commit"),
                "git_commit": after["manifest"].get("git_commit")}
    if not final and manual:
        evidence["native_config_hits"] = {"baseline": before["native_config_hits"], "candidate": after["native_config_hits"]}
        if before["config_inventory"] != after["config_inventory"]:
            evidence["config_inventory"] = {"baseline": before["config_inventory"], "candidate": after["config_inventory"]}
    if positive_only:
        if max(ratios) <= 1 and min(ratios) < Decimal("0.97"):
            return _decision("accepted", ["A matched workload improved by more than 3% without a regression"],
                             **evidence)
        return _decision("rejected", ["A matched workload slowed" if max(ratios) > 1 else
                                      "No matched benchmark workload improved by more than 3%"], **evidence)
    if max(ratios) > Decimal("1.02"):
        return _decision("rejected", ["A matched benchmark workload slowed by more than 2%"], **evidence)
    if min(ratios) <= Decimal("0.97"):
        return _decision("accepted", ["A matched benchmark workload improved by at least 3%"], **evidence)
    if old_count is not None and new_count is not None:
        if new_count < old_count:
            return _decision("accepted", ["Complete profiling shows fewer dispatches"], **evidence)
        return _decision("rejected", ["Benchmark gain is below 3% and complete profiling shows no dispatch reduction"],
                         **evidence)
    return _decision("pending", ["Benchmark gain is below 3% and dispatch coverage is incomplete"], **evidence)


def _integration_validation(plan: dict, verified: dict) -> dict:
    """Compare the integrated baseline against its same-round single-change control."""
    spec = plan["integration"]
    control_name = spec["control"]
    baseline = verified.get("baseline")
    control = verified.get(control_name)
    usable = bool(control and control["correctness"] == "passed"
                  and control["manifest"]["build_sha256"] == spec["seed_build_sha256"])
    result = {"control": control_name, "control_usable": usable, "status": "pending"}
    if not usable:
        return dict(result, reason="Missing a correct, verified single-change control")
    if baseline is None:
        return dict(result, reason="Missing verified integrated baseline evidence")
    if baseline["correctness"] != "passed":
        status = "rejected" if baseline["correctness"] == "failed" else "pending"
        return dict(result, status=status, reason="Integrated baseline lacks passing correctness evidence")
    if (not _same_replay(baseline["run"], control["run"])
            or control["manifest"].get("parent_manifest_sha256") != baseline["run"].get("manifest_sha256")
            or control["config_inventory"] != baseline["config_inventory"]):
        return dict(result, reason="Integration and control have incompatible replay evidence")
    try:
        rows, ratios = _timing_comparison(control["measurements"], baseline["measurements"])
    except (ValueError, DecimalException) as error:
        return dict(result, reason=str(error))
    slower = max(ratios) > 1
    return dict(result, status="rejected" if slower else "confirmed",
                reason="Integrated baseline slowed a matched workload" if slower
                else "Integrated baseline did not slow any matched workload",
                benchmark=rows, baseline_run_id=baseline["run"]["run_id"], control_run_id=control["run"]["run_id"])


def read_candidate_results(root: Path, *, positive_only: bool | None = None) -> tuple[dict, dict, dict[str, dict]]:
    """Read the returned descriptor, verified measurements and candidate decisions together."""
    plan, results, verified = _load_phase_results(root)
    if plan["phase"] not in ("round", "candidates"):
        raise ValueError("Candidate selection requires a candidates-phase return")
    if positive_only is None:
        positive_only = plan["phase"] == "round"
    before = verified.get("baseline")
    integration = _integration_validation(plan, verified) if "integration" in plan else None
    if integration is not None:
        results["integration_validation"] = integration
    decisions = {}
    for name in plan["candidates"]:
        after = verified.get(name)
        if integration is not None and name == integration["control"]:
            decisions[name] = _decision("control", [integration["reason"]])
        elif integration is not None and integration["status"] != "confirmed":
            decisions[name] = _decision("pending", ["Integrated baseline has not passed the control comparison"])
        elif after is None:
            case = results["cases"][name]
            reason = case.get("error", "Missing valid candidate run evidence")
            decisions[name] = _decision("pending" if case["status"] == "invalid" else "rejected", [reason])
        elif before is None:
            decisions[name] = _decision("pending", ["Missing valid native baseline run evidence"])
        else:
            decisions[name] = _compare_cases(before, after, final=False, positive_only=positive_only)
        if after is not None and "profiling" in after["record"]:
            decisions[name]["profiling"] = after["record"]["profiling"]
    return plan, results, decisions


def candidate_decisions(root: Path, *, positive_only: bool | None = None) -> dict[str, dict]:
    """Select single-change candidates from verified device results."""
    _, _, decisions = read_candidate_results(root, positive_only=positive_only)
    return decisions


def rank_candidates(decisions: dict[str, dict]) -> list[str]:
    eligible = [name for name, decision in decisions.items() if decision["eligible"]]
    return sorted(eligible, key=lambda name: Decimal(decisions[name]["score"]), reverse=True)


def winner_candidates(root: Path) -> list[str]:
    """Rank verified candidates that meet the strict round promotion threshold."""
    return rank_candidates(candidate_decisions(root, positive_only=True))


def final_decision(root: Path) -> dict:
    """Check whether a tuned final qualifies against its pinned baseline."""
    plan, results, verified = _load_phase_results(root)
    if plan["phase"] != "final":
        raise ValueError("Final acceptance requires a final-phase return")
    after = verified.get("final")
    if after is None:
        case = results["cases"]["final"]
        return _decision("pending" if case["status"] == "invalid" else "rejected",
                         [case.get("error", "Missing valid final run evidence")])
    try:
        before = _comparison_baseline(root, plan["round_id"])
    except CASE_ERRORS as error:
        return _decision("pending", [str(error)])
    return _compare_cases(before, after, final=True)


def _replay_environment(case: Path, *, visibility_only: bool = False) -> dict:
    environment = dict(os.environ)
    environment.pop(COMPARISON_RUN_ENV, None)
    for line in (case / "prof.sh").read_text(encoding="utf-8").splitlines():
        match = STATIC_EXPORT.match(line)
        if match is None or match[1] in PROFILE_INTERNAL_EXPORTS or (visibility_only and match[1] not in GPU_VISIBILITY):
            continue
        name = match[1]
        assignment = shlex.split(line, comments=True)
        if len(assignment) != 2 or "$" in assignment[1] or "`" in assignment[1]:
            raise ValueError(f"Cannot reproduce the replay's dynamic {name} export")
        environment[name] = assignment[1].split("=", 1)[1]
    return environment


def _measure_hbm(baseline: Path) -> Path:
    helper = Path(__file__).resolve().with_name(HBM_BENCHMARK)
    if not helper.is_file():
        raise ValueError(f"Missing HBM benchmark script: {helper}")
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S-%f")
    destination = baseline.parent / f"hbm_bandwidth_{timestamp}.json"
    environment = _replay_environment(baseline, visibility_only=True)
    # prof.sh invokes Bash's python under the inherited environment. Use the
    # same interpreter lookup rather than assuming the runner's python3 is it.
    command = ["bash", "-c", 'exec python "$@"', "kernelfde-hbm", str(helper),
               "--output", str(destination)]
    subprocess.run(command, cwd=baseline, check=True, env=environment,
                   stdout=sys.stderr, stderr=subprocess.STDOUT)
    if not destination.is_file():
        raise ValueError(f"HBM benchmark produced no report: {destination}")
    print(f"HBM bandwidth report: {destination}", file=sys.stderr, flush=True)
    return destination


def _associate_hbm_report(path: Path, baseline_run: dict) -> None:
    report = _json_object(path)
    environment = baseline_run.get("environment")
    build_id = baseline_run.get("build_id")
    if not isinstance(environment, dict) or not isinstance(build_id, str) or not BUILD_ID.fullmatch(build_id):
        raise ValueError("Incomplete baseline run identity")
    for section in ("device", "runtime"):
        if not isinstance(report.get(section), dict) or report[section] != environment.get(section):
            raise ValueError(f"Measured {section} differs from baseline replay")
    report.update(baseline_run_id=baseline_run["run_id"], baseline_build_id=build_id)
    _write_json(path, report)


def _run_correctness(root: Path, case: Path, comparison: Path, run: dict, *, benchmark_round: bool = False) -> None:
    checker = _evidence_file(root, "correctness_check.py")
    log_name = "output/correctness.log"
    environment = _replay_environment(case)
    mode = _execution_mode(case, run, benchmark_round=benchmark_round)
    environment.update(KERNELFDE_CORRECTNESS_COMPARISON=str(comparison),
                       KERNELFDE_CORRECTNESS_PROFILE_RUN=str(case / PROFILE_RUN),
                       KERNELFDE_CORRECTNESS_RUN_ID=run["run_id"], KERNELFDE_CORRECTNESS_MODE=mode)
    # Match the interpreter lookup used by prof.sh.
    command = ["bash", "-c", 'exec python "$@"', "kernelfde-correctness", str(checker), str(case)]
    with (case / log_name).open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=case, env=environment, check=False,
                                   stdout=log, stderr=subprocess.STDOUT)
    status = "passed" if completed.returncode == 0 else "failed"
    _write_json(case / CORRECTNESS, {"status": status, "evidence": log_name,
                                    **{key: run[key] for key in ("run_id", "build_sha256", "pt_sha256")}})
    print(f"{case.name}: correctness {status}", file=sys.stderr, flush=True)


def _profiling_paths(case: Path) -> set[str]:
    paths = {relative for relative in (COMPILED_KERNELS, DISPATCH_COVERAGE) if (case / relative).exists()}
    paths.update(f"output/{path.name}" for path in (case / "output").glob("dispatch_summary*.csv")
                 if DISPATCH_TABLE.fullmatch(f"output/{path.name}"))
    return paths


def _run_phase_case(root: Path, case: Path, comparison: Path, *, comparison_run: str | None,
                    checker: bool, mode: str | None, benchmark_round: bool = False) -> tuple[dict, dict, dict]:
    metadata = case / PROFILE_RUN
    previous = _baseline_previous_run(metadata)
    try:
        return _collect_case(root, case, comparison, previous, comparison_run=comparison_run,
                             checker=checker, mode=mode, benchmark_round=benchmark_round)
    except CASE_ERRORS:
        if benchmark_round:
            try:
                run = _fresh_baseline_run(metadata, previous, label=case.name)
            except CASE_ERRORS:
                pass
            else:
                _discard_benchmark_cache(case, run)
        raise


def _collect_case(root: Path, case: Path, comparison: Path, previous: tuple, *, comparison_run: str | None,
                  checker: bool, mode: str | None, benchmark_round: bool) -> tuple[dict, dict, dict]:
    benchmarks: list[Path] = []
    options = {"benchmark_stage": True} if benchmark_round else {}
    measured = _profile(case, comparison_run=comparison_run, benchmark_files=benchmarks, **options)
    _fresh_baseline_run(case / PROFILE_RUN, previous, label=case.name)
    manifest_sha = _file_digest(_evidence_file(case, MANIFEST))
    manifest, run = _verify_profile(case, manifest_sha)
    if checker:
        try:
            _run_correctness(root, case, comparison, run, benchmark_round=benchmark_round)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"{case.name}: could not run correctness check. {error}", file=sys.stderr, flush=True)
    benchmark_paths = [path.relative_to(case).as_posix() for path in benchmarks]
    exported_configs = _recorded_configs(run) if mode == "tune" else {}
    known_files = {MANIFEST, PROFILE_RUN, *benchmark_paths, *exported_configs}
    if not benchmark_round:
        known_files.update(_profiling_paths(case))
    files = {path: _file_digest(_evidence_file(case, path)) for path in sorted(known_files)}
    correctness = _checked_correctness(case, run, files)
    if correctness == "passed" and (case / SCATTER_BENCHMARK).is_file():
        try:
            path = _evidence_file(case, SCATTER_BENCHMARK)
            report = _json_object(path)
            if report.get("schema_version") != 1 or any(
                report.get(key) != run.get(key) for key in ("run_id", "build_sha256", "pt_sha256", "comparison_run_id")
            ):
                raise ValueError("Scatter timing does not belong to this run")
            files[SCATTER_BENCHMARK] = _file_digest(path)
        except CASE_ERRORS as error:
            print(f"{case.name}: Could not associate scatter timing. {error}", file=sys.stderr, flush=True)
    return {"status": "success", "run_id": run["run_id"], "files": files,
            "mode": mode, "correctness": correctness, "benchmark_files": benchmark_paths,
            "git_commit": manifest.get("git_commit")}, measured, run


def _preview_baseline(root: Path, round_id: str) -> tuple[dict, dict, str]:
    """Use the copied timing data for display without inspecting configuration files."""
    _, record = _comparison_record(root, round_id)
    baseline = root / "comparison/baseline"
    benchmarks = record.get("benchmark_files")
    if not isinstance(benchmarks, list) or not benchmarks or any(
        not isinstance(path, str) or not path.startswith("perf_out/") for path in benchmarks
    ):
        raise ValueError("Missing copied baseline benchmark files")
    _, run = _verify_profile(baseline, _file_digest(_evidence_file(baseline, MANIFEST)))
    if record.get("run_id") != run["run_id"]:
        raise ValueError("Copied baseline does not match the recorded run ID")
    timings = _read_measurements([_evidence_file(baseline, path) for path in benchmarks], baseline)
    return timings, run, _checked_correctness(baseline, run, {})


def _benchmark_cache_action(case: Path, run: dict, option: str) -> None:
    environment = dict(os.environ)
    environment.pop(COMPARISON_RUN_ENV, None)
    if run.get("comparison_run_id") is not None:
        environment[COMPARISON_RUN_ENV] = run["comparison_run_id"]
    subprocess.run(["bash", "prof.sh", option, run["run_id"]], cwd=case, check=True, env=environment,
                   stdout=sys.stderr, stderr=subprocess.STDOUT)


def _discard_benchmark_cache(case: Path, run: dict) -> None:
    try:
        _benchmark_cache_action(case, run, "--discard-benchmark-cache")
    except CASE_ERRORS as error:
        print(f"{case.name}: Could not discard benchmark cache. {error}", file=sys.stderr, flush=True)


def _profile_benchmark_case(case: Path, run: dict, record: dict, *, variant_recipe: str | None = None) -> None:
    print(f"\n=== {case.name} profiling ===", file=sys.stderr, flush=True)
    try:
        _benchmark_cache_action(case, run, "--profile-only")
        paths = _profiling_paths(case)
        if variant_recipe == WIDE_V_PROFILE:
            for artifact in (case / "output").iterdir():
                path = f"output/{artifact.name}"
                if GROUPED_IR.fullmatch(path) or GROUPED_XCD.fullmatch(path):
                    paths.add(path)
        files = {path: _file_digest(_evidence_file(case, path)) for path in sorted(paths)}
        profiling = {"status": "success", "run_id": run["run_id"], "files": files}
        if variant_recipe == WIDE_V_PROFILE:
            profiling.update(variant_recipe=variant_recipe, variants=_grouped_v_dispatches(case, files))
        _validate_optional_profile(case, run, profiling)
    except CASE_ERRORS as error:
        profiling = {"status": "failed", "error": str(error)}
        print(f"{case.name}: Profiling failed. {error}", file=sys.stderr, flush=True)
    record["profiling"] = profiling
    for path, digest in record["files"].items():
        if _file_digest(_evidence_file(case, path)) != digest:
            raise ValueError(f"Profiling changed the benchmark evidence: {path}")


def _profile_targets(plan: dict, case_dirs: dict[str, Path], cases: dict, profile_level: int) -> tuple[set[str], set[str]]:
    """Choose profiling targets and identify comparable manual timing rows."""
    correct = [name for name in plan["candidates"] if cases[name].get("correctness") == "passed"]
    manual_names = plan.get("manual_candidates", {}).keys() | plan.get("manual_replays", {}).keys()
    baseline_passed = cases["baseline"].get("correctness") == "passed"
    targets = {"baseline"} if plan.get("profile_baseline") and baseline_passed else set()
    if profile_level == 3:
        targets.update(correct)
        correct = [name for name in correct if name in manual_names]
    if not correct or not baseline_passed:
        return targets, set()

    checks = plan.get("config_checks")
    if not isinstance(checks, dict):
        print("Skipping profiling without valid build-time config checks", file=sys.stderr, flush=True)
        return targets, set()

    verified = {}
    for name in ("baseline", *correct):
        try:
            # prof.sh verified the sealed workspace before running. Use the build-time
            # witness on device, and recheck the config files when importing the return.
            verified[name] = _case_evidence(case_dirs[name], cases[name], expected_mode=plan["case_modes"][name],
                                            native_check=checks.get(name), benchmark_round=True,
                                            verify_config_files=False, manual=plan.get("manual_candidates", {}).get(name),
                                            manual_replay=plan.get("manual_replays", {}).get(name))
        except CASE_ERRORS as error:
            print(f"{name}: Cannot compare for profiling. {error}", file=sys.stderr, flush=True)
    if profile_level != 3 and "integration" in plan:
        integration = _integration_validation(plan, verified)
        if integration["control_usable"]:
            targets.add(integration["control"])
        verified.pop(integration["control"], None)
        if integration["status"] != "confirmed":
            return targets, set()
    baseline = verified.pop("baseline", None)
    if baseline is None:
        return targets, set()
    decisions = {name: _compare_cases(baseline, evidence, final=False, positive_only=True)
                 for name, evidence in verified.items()}
    if profile_level != 3:
        ranked = rank_candidates(decisions)
        targets.update(ranked[:1] if profile_level == 1 else ranked)
    comparable_manual = {name for name in manual_names if "benchmark" in decisions.get(name, {})}
    return targets, comparable_manual


def _prepare_manual_candidate(root: Path, case: Path) -> dict:
    helper = _evidence_file(root, "baseline/profile_workspace.py")
    result = subprocess.run([sys.executable, str(helper), "prepare-manual", str(case)],
                            capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip() or "Could not prepare the manual checkout")
    manifest = json.loads(result.stdout)
    if not isinstance(manifest, dict):
        raise ValueError("Manual preparation did not return a profiling manifest")
    if _manual_commit(case.name, manifest.get("manual")) != manifest.get("git_commit"):
        raise ValueError("Prepared manifest does not match the latest manual commit")
    return manifest


def _manual_config_hits(case: Path, module: str, device: dict) -> list[dict]:
    try:
        from manual_config_hits import check_config_hits
    except ModuleNotFoundError as error:
        if error.name != "manual_config_hits":
            raise
        from check_config_hits import check_config_hits
    exports = [f"{name}={value}" for name, value in _replay_environment(case).items()]
    return check_config_hits(case, module=module, device=device, environment=exports)


def _register_manual_candidates(root: Path, plan: dict) -> dict:
    previous = plan.get("manual_candidates", {})
    declared = [name for name in plan["candidates"] if name not in previous]
    original = set(declared)
    directory = root / "candidates"
    if not directory.exists():
        return plan
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
    ):
        raise ValueError("Expected a real candidates/ directory")
    dirs = [case for case in sorted(directory.iterdir()) if case.name not in original and not case.name.startswith(".")
            and (case.is_dir() or case.is_symlink())]
    if not previous and not dirs:
        return plan
    if any(not isinstance(plan.get(key), dict) for key in ("case_commits", "proposal_commits", "config_checks")):
        raise ValueError("Round descriptor is missing commit or configuration metadata for manual registration")

    modes = {name: mode for name, mode in plan["case_modes"].items() if name not in previous}
    commits = {name: commit for name, commit in plan["case_commits"].items() if name not in previous}
    proposals = {name: commit for name, commit in plan["proposal_commits"].items() if name not in previous}
    checks = {name: check for name, check in plan["config_checks"].items() if name not in previous}
    baseline_check = checks.get("baseline")
    device = baseline_check.get("device") if isinstance(baseline_check, dict) else None
    manual = {}
    for case in dirs:
        try:
            info = case.lstat()
            if (not _candidate_name(case.name) or not stat.S_ISDIR(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                raise ValueError("Expected a real candidate directory with a lowercase name")
            manifest = _prepare_manual_candidate(root, case)
        except CASE_ERRORS as error:
            print(f"{case.name}: Skipping manual candidate. {error}", file=sys.stderr, flush=True)
            continue

        metadata = manifest["manual"]
        name, mode, head = case.name, metadata["mode"], manifest["git_commit"]
        manual[name], modes[name], commits[name], proposals[name] = metadata, mode, head, head
        if mode == "native":
            try:
                if not isinstance(device, dict):
                    raise ValueError("Round baseline has no verified target device")
                hits = _manual_config_hits(case, plan["fixed_module"], device)
            except (*CASE_ERRORS, KeyError, ImportError) as error:
                print(f"{name}: Manual benchmark has no verified native configuration. {error}",
                      file=sys.stderr, flush=True)
            else:
                checks[name] = {"device": device, "hits": hits}

    effective = {**plan, "candidates": [*declared, *manual], "case_modes": modes, "case_commits": commits,
                 "proposal_commits": proposals, "config_checks": checks}
    if manual:
        effective["manual_candidates"] = manual
    else:
        effective.pop("manual_candidates", None)
    if effective != plan:
        _write_json(root / ROUND, effective)
    return effective


def _run_benchmark_round(root: Path, plan: dict, *, hbm_bandwidth: bool, profile_level: int) -> Path:
    paths = _phase_paths(plan)
    commits = plan.get("case_commits")
    if not isinstance(commits, dict) or commits.keys() != paths.keys() or any(
        not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", str(value)) for value in commits.values()
    ):
        raise ValueError("Round descriptor does not identify every case commit")
    descriptor_sha256 = _file_digest(root / ROUND)
    case_dirs = {name: root / relative for name, relative in paths.items()}
    for case in case_dirs.values():
        if not case.is_dir():
            raise ValueError(f"Missing planned case directory: {case}")
    hbm_report = None
    if hbm_bandwidth:
        try:
            hbm_report = _measure_hbm(case_dirs["baseline"])
        except CASE_ERRORS as error:
            print(f"HBM bandwidth: {error}", file=sys.stderr, flush=True)

    cases = {}
    timings = {}
    runs = {}
    for name, case in case_dirs.items():
        mode = plan["case_modes"][name]
        print(f"{name}: benchmark mode {mode}", file=sys.stderr, flush=True)
        try:
            baseline_id = runs.get("baseline", {}).get("run_id")
            record, measured, run = _run_phase_case(root, case, case_dirs["baseline"],
                                                    comparison_run=baseline_id, checker=bool(plan.get("checker")),
                                                    mode=mode, benchmark_round=True)
            if record["git_commit"] != commits[name]:
                _discard_benchmark_cache(case, run)
                raise ValueError("Benchmark was recorded on a different commit")
        except CASE_ERRORS as error:
            cases[name] = {"status": "failed", "error": str(error), "mode": mode, "git_commit": commits[name]}
            continue
        record["profiling"] = {"status": "not-requested"}
        cases[name], timings[name], runs[name] = record, measured, run

    baseline = timings.get("baseline")
    baseline_run = runs.get("baseline")
    targets, comparable_manual = _profile_targets(plan, case_dirs, cases, profile_level)
    manual_names = plan.get("manual_candidates", {}).keys() | plan.get("manual_replays", {}).keys()
    variants = plan.get("profile_variants", {})
    for name, run in runs.items():
        case = case_dirs[name]
        if name not in targets:
            _discard_benchmark_cache(case, run)
            continue
        try:
            _profile_benchmark_case(case, run, cases[name], variant_recipe=variants.get(name))
        except CASE_ERRORS as error:
            cases[name].update(status="failed", error=str(error))

    rows = []
    for name, record in cases.items():
        if record["status"] == "failed":
            report_rows = [_failed_row(name, record["error"])]
        else:
            reference = None
            if (baseline_run is not None and cases["baseline"].get("correctness") == record["correctness"] == "passed"
                    and (name == "baseline" or _same_replay(baseline_run, runs[name]))
                    and (name not in manual_names or name in comparable_manual)):
                reference = baseline
            try:
                report_rows = _summary_rows(name, reference, timings[name])
            except (ValueError, DecimalException):
                report_rows = _summary_rows(name, None, timings[name])
        rows.extend(dict(row, git_commit=record["git_commit"], run_id=record.get("run_id", "")) for row in report_rows)

    if hbm_report is not None and baseline_run is not None:
        try:
            _associate_hbm_report(hbm_report, baseline_run)
        except CASE_ERRORS as error:
            print(f"HBM bandwidth: Could not link report to baseline run. {error}", file=sys.stderr, flush=True)
    if descriptor_sha256 != _file_digest(root / ROUND):
        raise ValueError("Round descriptor changed during the benchmark and profiling run")
    summary = _save_summary(root / "candidates", rows, ROUND_SUMMARY_FIELDS)
    # Keep optional reference measurements outside all operator timing and profiling.
    try:
        from round_peaks import finish_peaks

        peaks = finish_peaks(root, plan, baseline_run)
    except Exception as error:
        # Optional device probes must never discard a completed benchmark or its checks.
        peaks = {"source": "unavailable", "reason": str(error)}
    if peaks.get("reason"):
        print(f"Hardware peaks: {peaks['reason']}", file=sys.stderr, flush=True)
    _write_json(root / RESULTS, {**{key: plan[key] for key in ("schema_version", "phase", "round_id")},
                                 "descriptor_sha256": descriptor_sha256,
                                 "hardware_peaks": peaks, "profile_level": profile_level,
                                 "baseline_git_commit": commits["baseline"],
                                 "baseline_run_id": cases["baseline"].get("run_id"),
                                 "summary_csv": summary.relative_to(root).as_posix(),
                                 "summary_sha256": _file_digest(summary), "cases": cases})
    _print_summary(rows, ROUND_SUMMARY_FIELDS)
    return summary


def _run_phase(root: Path, *, hbm_bandwidth: bool) -> Path:
    plan = _read_phase(root)
    paths = _phase_paths(plan)
    for relative in paths.values():
        if not (root / relative).is_dir():
            raise ValueError(f"Missing planned case directory: {root / relative}")
    final = plan["phase"] == "final"
    comparison = root / ("comparison/baseline" if final else "baseline")
    hbm_report = None
    if hbm_bandwidth:
        try:
            hbm_report = _measure_hbm(root / ("final" if final else "baseline"))
        except CASE_ERRORS as error:
            print(f"HBM bandwidth: {error}", file=sys.stderr, flush=True)

    baseline = baseline_run = None
    baseline_correctness = "unverified"
    rows = []
    if final:
        try:
            baseline, baseline_run, baseline_correctness = _preview_baseline(root, plan["round_id"])
        except CASE_ERRORS as error:
            rows.append(_failed_row("baseline", error))
        else:
            rows.extend(_summary_rows("baseline", baseline if baseline_correctness == "passed" else None, baseline))

    cases = {}
    for name, relative in paths.items():
        mode = (plan.get("case_modes") or {}).get(name)
        if mode is not None:
            print(f"{name}: profiling mode {mode}", file=sys.stderr, flush=True)
        try:
            comparison_run_id = baseline_run["run_id"] if baseline_run is not None else None
            case, measured, run = _run_phase_case(root, root / relative, comparison,
                                                  comparison_run=comparison_run_id, checker=bool(plan.get("checker")),
                                                  mode=mode)
        except CASE_ERRORS as error:
            cases[name] = {"status": "failed", "error": str(error), "mode": mode}
            rows.append(_failed_row(name, error))
            continue
        cases[name] = case
        if name == "baseline":
            baseline, baseline_run, baseline_correctness = measured, run, case["correctness"]
        comparable = None
        if baseline_run is not None and baseline_correctness == case["correctness"] == "passed" and (
            name == "baseline" or _same_replay(baseline_run, run)
        ):
            comparable = baseline
        try:
            rows.extend(_summary_rows(name, comparable, measured))
        except CASE_ERRORS as error:
            rows.append(_failed_row(name, error))

    if hbm_report is not None and baseline_run is not None:
        try:
            _associate_hbm_report(hbm_report, baseline_run)
        except CASE_ERRORS as error:
            print(f"HBM bandwidth: Could not link report to baseline run. {error}", file=sys.stderr, flush=True)
    _write_json(root / RESULTS, {**{key: plan[key] for key in ("schema_version", "phase", "round_id")},
                                 "descriptor_sha256": _file_digest(root / ROUND), "cases": cases})
    summary = _save_summary(root if final else root / "candidates", rows)
    _print_summary(rows)
    return summary


def run_round(root: Path, *, all_candidates: bool = False, hbm_bandwidth: bool = False,
              profile_level: int | None = None) -> Path:
    if profile_level is not None and (type(profile_level) is not int or profile_level not in (1, 2, 3)):
        raise ValueError("Profile level must be 1, 2 or 3")
    if (root / ROUND).is_file():
        root = root.resolve()
        plan = _read_phase(root)
        if plan["phase"] == "round":
            plan = _register_manual_candidates(root, plan)
            if profile_level is None:
                profile_level = plan.get("profile_level", 1)
            return _run_benchmark_round(root, plan, hbm_bandwidth=hbm_bandwidth, profile_level=profile_level)
        if profile_level in (None, 1):
            return _run_phase(root, hbm_bandwidth=hbm_bandwidth)
    if profile_level not in (None, 1):
        raise ValueError("--profile-level 2 and 3 require a benchmark-first round package")
    baseline_root, *candidates = _ordered_cases(root.resolve(), all_candidates=all_candidates)
    hbm_report = None
    if hbm_bandwidth:
        try:
            hbm_report = _measure_hbm(baseline_root)
        except CASE_ERRORS as error:
            print(f"HBM bandwidth: {error}", file=sys.stderr, flush=True)

    same_round = set()
    manifest_errors = {}
    for candidate in candidates:
        try:
            manifest = _json_object(candidate / "profile-manifest.json")
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            manifest_errors[candidate] = error
        else:
            if manifest.get("comparison_run_id") == "same-round":
                same_round.add(candidate)

    baseline = comparison_run = None
    baseline_run = None
    metadata_error = None
    needs_baseline_run = bool(same_round) or hbm_report is not None
    if needs_baseline_run:
        metadata = baseline_root / "output/profile-run.json"
        try:
            previous = _baseline_previous_run(metadata)
        except OSError as error:
            metadata_error = error
    try:
        measured = _profile(baseline_root, bench_only=True)
        rows = _summary_rows(baseline_root.name, measured, measured)
        baseline = measured
    except CASE_ERRORS as error:
        rows = [_failed_row(baseline_root.name, error)]
    else:
        if needs_baseline_run and metadata_error is None:
            try:
                baseline_run = _fresh_baseline_run(metadata, previous)
                comparison_run = baseline_run["run_id"]
            except (OSError, ValueError) as error:
                metadata_error = error

    if hbm_report is not None:
        try:
            if metadata_error is not None:
                raise metadata_error
            if baseline_run is None:
                raise ValueError("Baseline replay did not complete")
            _associate_hbm_report(hbm_report, baseline_run)
        except CASE_ERRORS as error:
            print(f"HBM bandwidth: Could not link report to baseline run. {error}", file=sys.stderr, flush=True)

    for candidate in candidates:
        if candidate in manifest_errors:
            rows.append(_failed_row(candidate.name, manifest_errors[candidate]))
            continue
        try:
            needs_metadata = candidate in same_round
            run_id = comparison_run if needs_metadata else None
            measured = _profile(candidate, comparison_run=run_id)
            can_compare = not needs_metadata or run_id is not None
            candidate_rows = _summary_rows(candidate.name, baseline if can_compare else None, measured)
            if needs_metadata and metadata_error is not None:
                print(f"{candidate.name}: Same-round baseline run ID unavailable. {metadata_error}",
                      file=sys.stderr, flush=True)
            rows.extend(candidate_rows)
        except CASE_ERRORS as error:
            rows.append(_failed_row(candidate.name, error))
    summary = _save_summary(root / "candidates", rows)
    _print_summary(rows)
    return summary


def _archive_return(root: Path) -> Path:
    root = root.resolve()
    suffix = "-return.tar.gz"
    destination = root / f"{root.name}{suffix}"
    temp_prefix = f".{destination.name}."
    with tempfile.NamedTemporaryFile(dir=root, prefix=temp_prefix, suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)

    def include(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parent, _, name = member.name.rpartition("/")
        if parent == root.name and (name.endswith(suffix) or name.startswith(temp_prefix)):
            return None
        return member

    try:
        with tarfile.open(staged, "w:gz", dereference=False, compresslevel=3) as archive:
            archive.add(root, arcname=root.name, filter=include)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination


def _shared_input_links(root: Path, plan: dict) -> dict[Path, str]:
    if plan["phase"] not in ("round", "candidates"):
        return {}
    baseline = root / "baseline"
    manifest = _json_object(_evidence_file(baseline, MANIFEST))
    relative = manifest.get("pt_path")
    if not isinstance(relative, str) or not re.fullmatch(r"inputs/[^/\\:]+\.pt", relative):
        raise ValueError("Invalid shared baseline PT path")
    original = _evidence_file(baseline, relative)
    link = f"../../../baseline/{relative}"
    links = {}
    for name in plan["candidates"]:
        candidate = root / "candidates" / name / relative
        if candidate.is_symlink():
            if candidate.readlink().as_posix() != link:
                raise ValueError(f"Unexpected shared PT target: {candidate}")
        elif candidate.is_file():
            if not candidate.samefile(original) and not (
                (candidate.stat().st_size == len(link.encode()) and candidate.read_bytes() == link.encode())
                or _file_digest(candidate) == manifest.get("pt_sha256")
            ):
                raise ValueError(f"Candidate PT differs from the baseline: {candidate}")
        else:
            continue
        links[candidate] = link
    return links


def write_round_zip(root: Path, destination: Path) -> Path:
    """Write a phase delivery or return ZIP, keeping the PT links relative."""
    root = root.resolve()
    destination = destination.absolute()
    plan = _read_phase(root)
    links = _shared_input_links(root, plan)
    registered = set(plan["candidates"])
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp",
                                     delete=False) as stream:
        staged = Path(stream.name)
    try:
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            archive.write(root, root.name)
            for path in sorted(root.rglob("*")):
                relative = path.relative_to(root)
                parts = relative.parts
                if (plan["phase"] == "round" and len(parts) >= 2 and parts[0] == "candidates"
                        and parts[1] not in registered
                        and (len(parts) > 2 or path.is_dir() or path.is_symlink())):
                    continue
                if path in {staged, destination} or "__pycache__" in parts or any(
                    part.startswith(".triton-cache.") for part in parts
                ) or any(
                    parent == ".git" and child in {"hooks", "hooks-disabled"} for parent, child in zip(parts, parts[1:])
                ) or (len(parts) == 1 and (path.name.endswith(("-return.zip", "-return.tar.gz"))
                                           or path.name.startswith(f".{destination.name}."))):
                    continue
                if path.name.endswith(".lock"):
                    raise ValueError(f"Active operation in round directory: {relative}")
                member = f"{root.name}/{relative.as_posix()}"
                if path in links:
                    info = zipfile.ZipInfo(member)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    archive.writestr(info, links[path])
                    continue
                info = path.lstat()
                if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)) or (
                    getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                ):
                    raise ValueError(f"Unexpected linked or special archive member: {relative}")
                archive.write(path, member)
        with zipfile.ZipFile(staged) as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise ValueError(f"Round ZIP verification failed: {damaged}")
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("round_root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--all-candidates", action="store_true",
                        help="For legacy packages, run every candidate instead of only full_opts.")
    parser.add_argument("-p", "--profile-level", type=int, choices=(1, 2, 3),
                        help="Override the package default. Profile the best correct candidate with over 3%% gain (1), "
                             "every correct candidate with over 3%% gain (2), or every correct candidate (3).")
    parser.add_argument("--hbm-bandwidth", action="store_true",
                        help="Measure streaming read/write bandwidth before running the baseline and candidates.")
    args = parser.parse_args()
    try:
        summary = run_round(args.round_root, all_candidates=args.all_candidates,
                            hbm_bandwidth=args.hbm_bandwidth, profile_level=args.profile_level)
    except (csv.Error, OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Cannot complete optimization round: {error}", file=sys.stderr)
        return 1
    print(f"Summary: {summary}", file=sys.stderr)
    try:
        root = args.round_root.resolve()
        if (root / ROUND).is_file():
            plan = _read_phase(root)
            name = plan["round_id"] if plan["phase"] == "round" else f"{plan['round_id']}-{plan['phase']}"
            archive = write_round_zip(root, root / f"{name}-return.zip")
        else:
            archive = _archive_return(root)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        print(f"Cannot write return archive: {error}", file=sys.stderr)
        return 1
    print(f"Return archive: {archive}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
