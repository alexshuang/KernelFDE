"""Run a KernelFDE round and compare Triton benchmark durations."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, DecimalException, InvalidOperation
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile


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
HBM_BENCHMARK = "hbm_bandwidth.py"
GPU_VISIBILITY = re.compile(r"^export (CUDA_VISIBLE_DEVICES|HIP_VISIBLE_DEVICES|ROCR_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL)=")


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


def _profile(root: Path, *, bench_only: bool = False, comparison_run: str | None = None) -> dict:
    print(f"\n=== {root.name} ===", file=sys.stderr, flush=True)
    if not (root / "prof.sh").is_file():
        raise ValueError(f"Missing profiling entry: {root / 'prof.sh'}")
    before = _snapshot(root)
    environment = dict(os.environ)
    environment.pop(COMPARISON_RUN_ENV, None)
    if comparison_run is not None:
        environment[COMPARISON_RUN_ENV] = comparison_run
    command = ["bash", "prof.sh"]
    if bench_only:
        command.append("--bench-only")
    subprocess.run(command, cwd=root, check=True, env=environment,
                   stdout=sys.stderr, stderr=subprocess.STDOUT)
    fresh = [path for path, stamp in _snapshot(root).items() if before.get(path) != stamp]
    if not fresh:
        raise ValueError(f"Profile produced no fresh benchmark CSV files: {root / 'perf_out'}")
    return _read_measurements(fresh, root)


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


def _print_summary(rows: list[dict]) -> None:
    print(" | ".join(SUMMARY_FIELDS), flush=True)
    for row in rows:
        print(" | ".join(row[field] or "-" for field in SUMMARY_FIELDS), flush=True)


def _save_summary(candidates: Path, rows: list[dict]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d%H%M%S-%f")
    destination = candidates / f"optimize_summary_{stamp}.csv"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", prefix=".optimize-summary-",
                                     dir=candidates, delete=False) as stream:
        staged = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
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


def _fresh_baseline_run(path: Path, previous: tuple[tuple[int, int, int, int] | None, object]) -> dict:
    last_stamp, last_id = previous
    try:
        current_stamp = _stamp(path)
    except FileNotFoundError:
        current_stamp = None
    if current_stamp is None or current_stamp == last_stamp:
        raise ValueError(f"Profile produced no fresh same-round baseline metadata: {path}")
    record = _json_object(path)
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError(f"Invalid same-round baseline run ID: {run_id!r}")
    if run_id == last_id:
        raise ValueError(f"Profile reused the previous same-round baseline run ID: {run_id}")
    return record


def _measure_hbm(baseline: Path) -> Path:
    helper = Path(__file__).resolve().with_name(HBM_BENCHMARK)
    if not helper.is_file():
        raise ValueError(f"Missing HBM benchmark script: {helper}")
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S-%f")
    destination = baseline.parent / f"hbm_bandwidth_{timestamp}.json"
    environment = dict(os.environ)
    environment.pop(COMPARISON_RUN_ENV, None)
    for line in (baseline / "prof.sh").read_text(encoding="utf-8").splitlines():
        match = GPU_VISIBILITY.match(line)
        if match:
            name = match.group(1)
            assignment = shlex.split(line, comments=True)
            if len(assignment) != 2 or "$" in assignment[1] or "`" in assignment[1]:
                raise ValueError(f"Cannot reproduce baseline's dynamic {name} export")
            environment[name] = assignment[1].split("=", 1)[1]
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
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def run_round(root: Path, *, all_candidates: bool = False, hbm_bandwidth: bool = False) -> Path:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("round_root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--all-candidates", action="store_true",
                        help="Benchmark and profile every candidate. Defaults to full_opts. The baseline only runs the benchmark.")
    parser.add_argument("--hbm-bandwidth", action="store_true",
                        help="Measure streaming read/write bandwidth before running the baseline and candidates.")
    args = parser.parse_args()
    try:
        summary = run_round(args.round_root, all_candidates=args.all_candidates,
                            hbm_bandwidth=args.hbm_bandwidth)
    except (csv.Error, OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Cannot complete optimization round: {error}", file=sys.stderr)
        return 1
    print(f"Summary: {summary}", file=sys.stderr)
    try:
        archive = _archive_return(args.round_root)
    except (OSError, tarfile.TarError) as error:
        print(f"Cannot write return archive: {error}", file=sys.stderr)
        return 1
    print(f"Return archive: {archive}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
