"""Record and compare profiling returns in an operator's Markdown journal."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile


WORKSPACE_TOOLS = Path(__file__).resolve().parents[2] / "standalone-triton-op" / "scripts"
sys.path.insert(0, str(WORKSPACE_TOOLS))
from profile_workspace import load_verified


TITLE = "# 优化日志\n"
HEADING = re.compile(r"^## ([0-9a-f]{12}/[0-9]{4,})[ \t]*$", re.MULTILINE)
SHA256 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[0-9a-f]{32}")
CSV_FILES = ("summary.csv", "details.csv", "thread_trace.csv")
IR_SUFFIXES = (".amdgcn", ".ttgir", ".llir")
TIME_TO_NS = {"ns": 1, "us": 1_000, "µs": 1_000, "μs": 1_000, "ms": 1_000_000, "s": 1_000_000_000}
TIME_SUFFIX = re.compile(r"(?:^|[\s(\[])(ns|us|µs|μs|ms|s)[)\]]?$")
NUMBER_CELL = re.compile(r"([+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*([^\d.,\s].*)?")
METRIC_KEYS = ("source", "kernel", "launch", "protocol", "case", "name")
PROVENANCE_KEYS = (
    "operator", "entry", "build_sha256", "build_id", "code_sha256", "pt_sha256",
    "proposal_id", "comparison_run_id",
)


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _require_digest(value: object, label: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _read_object(path: Path) -> dict:
    result = _object(json.loads(path.read_text(encoding="utf-8-sig")), str(path))
    canonical_json(result)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or path.as_posix() != relative or any(
        part == ".." or ":" in part or "\\" in part for part in path.parts
    ):
        raise ValueError(f"Invalid relative artifact path: {relative}")
    current = root
    for part in path.parts:
        current = current / part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"Linked artifact path: {relative}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Artifact is not a regular file: {relative}")
    return current


def _description(text: object) -> str:
    value = _required_text(text, "text").replace("\r\n", "\n").replace("\r", "\n")
    if HEADING.search(value):
        raise ValueError("Journal event headings are reserved for generated event IDs")
    return value


def _read_journal(path: Path) -> tuple[str, list[dict]]:
    if not path.exists():
        return TITLE, []
    text = path.read_text(encoding="utf-8")
    headings = list(HEADING.finditer(text))
    if text[:headings[0].start() if headings else len(text)].strip() != TITLE.strip():
        raise ValueError(f"Unexpected journal header: {path}")
    events = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        section = text[heading.end():end].rstrip("\n")
        _, separator, encoded = section.rpartition("\n\n```json\n")
        if not separator or not encoded.endswith("\n```"):
            raise ValueError(f"Missing journal data block: {heading[1]}")
        event = _object(json.loads(encoded[:-4]), heading[1])
        digest = _require_digest(event.get("build_sha256"), "build_sha256")
        if heading[1] != event.get("id") or heading[1] != f"{digest[:12]}/{index + 1:04d}":
            raise ValueError(f"Invalid journal event ID: {heading[1]}")
        _check_identity(events, event)
        events.append(event)
    return text, events


@contextmanager
def _journal_lock(log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    lock = log.with_name(log.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ValueError(f"Optimization journal is locked: {lock}") from error
    try:
        os.close(descriptor)
        yield
    finally:
        lock.unlink()


def _write_event(log: Path, text: str, events: list[dict], event: dict) -> dict:
    event = dict(event, id=f"{event['build_sha256'][:12]}/{len(events) + 1:04d}")
    if event["type"] == "suggestion":
        event["proposal_id"] = event["id"]
    block = json.dumps(event, ensure_ascii=False, indent=2, allow_nan=False)
    addition = f"\n## {event['id']}\n\n{event['text']}\n\n```json\n{block}\n```\n"
    descriptor, name = tempfile.mkstemp(prefix=f".{log.name}.", dir=log.parent)
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text.rstrip("\n") + "\n" + addition)
        os.replace(temp, log)
    finally:
        temp.unlink(missing_ok=True)
    return event


def _check_identity(events: list[dict], event: dict) -> None:
    _required_text(event.get("operator"), "operator")
    digest = _require_digest(event.get("build_sha256"), "build_sha256")
    if events and events[0]["operator"] != event["operator"]:
        raise ValueError("Operator differs from this journal")
    if any(previous["build_sha256"][:12] == digest[:12] and previous["build_sha256"] != digest for previous in events):
        raise ValueError(f"Short build ID collision: {digest[:12]}")


def _find_run(events: list[dict], run_id: str | None) -> dict | None:
    return next((event for event in events if event["type"] == "return" and event["run_id"] == run_id), None)


def _proposal(events: list[dict], proposal_id: str | None) -> dict | None:
    if proposal_id is None:
        return None
    proposal = next((event for event in events if event["type"] == "suggestion" and event["id"] == proposal_id), None)
    if proposal is None:
        raise ValueError(f"Unknown suggestion event: {proposal_id}")
    return proposal


def append(log: Path, record: dict) -> dict:
    kind = record.get("type")
    if kind not in ("analysis", "suggestion", "change"):
        raise ValueError("append accepts analysis, suggestion or change records")
    keys = ("operator", "build_sha256", "proposal_id", "comparison_run_id", "run_id", "evidence")
    event = {key: record[key] for key in keys if key in record}
    event.update(type=kind, text=_description(record.get("text")))
    with _journal_lock(log):
        text, events = _read_journal(log)
        _check_identity(events, event)
        if kind == "suggestion" and event.get("proposal_id") is not None:
            raise ValueError("A suggestion's proposal ID is assigned by the journal")
        if kind == "change" and event.get("proposal_id") is None:
            raise ValueError("A candidate change needs a suggestion event ID")
        _proposal(events, event.get("proposal_id"))
        if event.get("run_id") is not None:
            run = _find_run(events, event["run_id"])
            if run is None or run["build_sha256"] != event["build_sha256"]:
                raise ValueError("The run does not match this event's build")
        if kind == "suggestion" and event.get("comparison_run_id") is not None:
            before = _find_run(events, event["comparison_run_id"])
            if before is None or before["build_sha256"] != event["build_sha256"]:
                raise ValueError("The suggestion's baseline run does not match its build")
        return _write_event(log, text, events, event)


def _read_return(root: Path) -> tuple[dict, dict[str, str]]:
    manifest = load_verified(root)
    run_path = _artifact(root, "output/profile-run.json")
    run = _read_object(run_path)
    run_id = run.get("run_id")
    if run.get("schema_version") != 1 or not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid profile run schema or run ID")
    for key in PROVENANCE_KEYS:
        if run.get(key) != manifest.get(key):
            raise ValueError(f"Profile run does not match the workspace: {key}")
    if run.get("manifest_sha256") != _sha256(_artifact(root, "profile-manifest.json")):
        raise ValueError("Profile run does not match the workspace manifest digest")
    parent_sha256 = manifest.get("parent_manifest_sha256")
    if parent_sha256 is not None:
        _require_digest(parent_sha256, "parent_manifest_sha256")
    run["parent_manifest_sha256"] = parent_sha256
    _object(run.get("environment"), "environment")

    paths = {"output/profile-run.json"}
    output = root / "output"
    for name in CSV_FILES:
        path = output / name
        if path.exists() or path.is_symlink():
            paths.add(f"output/{name}")
    for extension in IR_SUFFIXES:
        paths.update(path.relative_to(root).as_posix() for path in output.rglob(f"*{extension}"))
    effective_configs = run.get("effective_configs", [])
    if not isinstance(effective_configs, list):
        raise ValueError("effective_configs must be a list")
    configs = {}
    for item in effective_configs:
        config = _object(item, "effective configuration")
        path = _required_text(config.get("path"), "effective configuration path")
        if not path.startswith("output/configs/") or not path.endswith(".json") or path in configs:
            raise ValueError(f"Invalid effective configuration path: {path}")
        configs[path] = _require_digest(config.get("sha256"), path)
    artifact_digests = {path: _sha256(_artifact(root, path)) for path in sorted(paths | configs.keys())}
    if any(artifact_digests[path] != digest for path, digest in configs.items()):
        raise ValueError("Effective configuration differs from the stamped profiling run")
    return run, artifact_digests


def _csv_rows(path: Path, indices: set[int], delimiter: str | None) -> dict[int, list[str]]:
    with path.open("rb") as stream:
        prefix = stream.read(2)
    encodings = ("utf-16",) if prefix in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "gb18030")
    for encoding in encodings:
        try:
            with path.open(encoding=encoding, newline="") as stream:
                separator = delimiter
                if separator is None:
                    sample = stream.read(8192)
                    try:
                        separator = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
                    except csv.Error:
                        separator = ","
                    stream.seek(0)
                rows = {}
                for index, row in enumerate(csv.reader(stream, delimiter=separator, strict=True), 1):
                    if index in indices:
                        rows[index] = [cell.strip() for cell in row]
                    if index == max(indices):
                        return rows
                raise ValueError("Cited CSV row does not exist")
        except UnicodeDecodeError:
            continue
        except csv.Error as error:
            raise ValueError(f"Cannot parse cited CSV records: {error}") from error
    raise ValueError("Cannot decode CSV as UTF-8, BOM-marked UTF-16 or GB18030")


def _csv_field(header: list[str], record: list[str], name: str) -> str:
    indices = [index for index, label in enumerate(header) if label == name]
    if len(indices) != 1 or indices[0] >= len(record):
        raise ValueError(f"Cited CSV field is missing or ambiguous: {name}")
    return record[indices[0]]


def _xcompute_evidence(root: Path, evidence: dict, metric: dict) -> str:
    row_number = evidence.get("row")
    header_number = evidence.get("header_row", 1)
    if any(type(number) is not int or number < 1 for number in (row_number, header_number)):
        raise ValueError("XCompute row and header_row must be positive CSV record numbers")
    delimiter = evidence.get("delimiter")
    if delimiter not in (None, ",", ";", "\t"):
        raise ValueError("CSV delimiter must be comma, semicolon or tab")
    field = _required_text(evidence.get("field"), "XCompute metric field")
    path = _artifact(root, "output/summary.csv")
    rows = _csv_rows(path, {row_number, header_number}, delimiter)
    header, row = rows[header_number], rows[row_number]
    raw = _csv_field(header, row, field)
    cell = NUMBER_CELL.fullmatch(raw)
    if cell is None or (cell[1].count(",") == 1 and "." not in cell[1]):
        raise ValueError(f"Cannot identify a numeric value in the cited XCompute cell: {raw!r}")
    if float(cell[1].replace(",", "")) != metric["value"]:
        raise ValueError("Reported XCompute value differs from the cited CSV cell")
    if metric["unit"] in TIME_TO_NS:
        unit_field = evidence.get("unit_field")
        unit_cell = _csv_field(header, row, _required_text(unit_field, "unit_field")) if unit_field is not None else ""
        observed = [TIME_SUFFIX.search(value.lower()) for value in (cell[2] or "", field, unit_cell)]
        observed_scales = {TIME_TO_NS[match[1]] for match in observed if match}
        if observed_scales != {TIME_TO_NS[metric["unit"]]}:
            raise ValueError("Reported time unit is missing or differs from the cited XCompute value/header")
    return raw


def _evidence_file(root: Path, path: str, artifacts: dict[str, str]) -> None:
    if not path.startswith("output/") or path in {"output/profile-run.json", *(f"output/{name}" for name in CSV_FILES)} or not path.endswith((".csv", ".json", ".log", ".txt")):
        raise ValueError("Evidence must cite its own CSV/JSON/log/text file under output/")
    if path not in artifacts:
        artifacts[path] = _sha256(_artifact(root, path))


def _metric(root: Path, candidate: object, artifacts: dict[str, str]) -> dict:
    raw = _object(candidate, "metric")
    metric = {key: _required_text(raw.get(key), key) for key in METRIC_KEYS if key != "name"}
    metric["name"] = _required_text(raw.get("name", "duration"), "name")
    metric["unit"] = _required_text(raw.get("unit"), "unit")
    value = raw.get("value")
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("Metric value must be finite and numeric")
    metric["value"] = value
    evidence = dict(_object(raw.get("evidence"), "metric evidence"))
    path = _required_text(evidence.get("path"), "metric evidence path")
    if metric["source"] == "xcompute":
        if path != "output/summary.csv" or path not in artifacts:
            raise ValueError("An XCompute metric must cite output/summary.csv")
        evidence["csv_value"] = _xcompute_evidence(root, evidence, metric)
    elif metric["source"] == "benchmark":
        _evidence_file(root, path, artifacts)
    else:
        raise ValueError("Metric source must be xcompute or benchmark")
    metric["evidence"] = evidence
    return metric


def _normalize_report(root: Path, report: dict, artifacts: dict[str, str]) -> dict:
    correctness = _object(report.get("correctness"), "correctness")
    status = correctness.get("status")
    if status not in ("passed", "failed", "unverified"):
        raise ValueError("Correctness status must be passed, failed or unverified")
    if status == "passed":
        evidence = _required_text(correctness.get("evidence"), "Passing correctness evidence")
        if evidence.startswith("output/") and not any(character.isspace() for character in evidence):
            _evidence_file(root, evidence.split("#", 1)[0], artifacts)
    if "path" in correctness:
        _evidence_file(root, _required_text(correctness["path"], "correctness evidence path"), artifacts)
    raw_metrics = report.get("metrics")
    if not isinstance(raw_metrics, list):
        raise ValueError("metrics must be a list")
    metrics = [_metric(root, candidate, artifacts) for candidate in raw_metrics]
    if len({_metric_key(metric) for metric in metrics}) != len(metrics):
        raise ValueError("Duplicate measurement identity in report")
    return {
        "text": _description(report.get("text", "已归档本次设备回传。")),
        "correctness": correctness,
        "metrics": metrics,
    }


def _metric_key(metric: dict) -> tuple[str, ...]:
    return tuple(metric[key] for key in METRIC_KEYS)


def _elapsed_ns(metric: dict) -> float | None:
    factor = TIME_TO_NS.get(metric["unit"])
    if factor is None or metric["value"] <= 0:
        return None
    duration = metric["value"] * float(factor)
    return duration if math.isfinite(duration) else None


def _compare(events: list[dict], event: dict, proposal: dict | None) -> dict:
    before_id = event["comparison_run_id"]
    if before_id is None and proposal is None:
        return {"status": "baseline", "metrics": []}

    before = _find_run(events, before_id)
    reason = _incomparability(before, event, proposal)
    if reason:
        return {"status": "incompatible", "reason": reason, "metrics": []}

    old_metrics = {_metric_key(metric): metric for metric in before["metrics"]}
    changes = []
    for current in event["metrics"]:
        old = old_metrics.get(_metric_key(current))
        if old is None:
            continue
        prior_ns, current_ns = _elapsed_ns(old), _elapsed_ns(current)
        if prior_ns is None or current_ns is None:
            continue
        speedup = prior_ns / current_ns
        decrease_pct = (1 - current_ns / prior_ns) * 100
        if not (math.isfinite(speedup) and math.isfinite(decrease_pct)):
            continue
        changes.append({
            **{key: current[key] for key in METRIC_KEYS},
            "before": {"value": old["value"], "unit": old["unit"]},
            "after": {"value": current["value"], "unit": current["unit"]},
            "speedup": speedup,
            "decrease_pct": decrease_pct,
        })
    if not changes:
        return {"status": "incompatible", "reason": "no_matching_time_metrics", "metrics": []}
    return {"status": "compared", "metrics": changes}


def _incomparability(before: dict | None, event: dict, proposal: dict | None) -> str | None:
    if before is None:
        return "comparison_run_missing"
    parent_sha256 = event["parent_manifest_sha256"]
    if parent_sha256 is not None and parent_sha256 != before["manifest_sha256"]:
        return "comparison_manifest_mismatch"
    if proposal is not None and before["proposal_id"] != proposal["id"]:
        pinned_run = proposal.get("comparison_run_id")
        if before["build_sha256"] != proposal["build_sha256"] or (pinned_run and before["run_id"] != pinned_run):
            return "comparison_run_outside_suggestion"
    if any(candidate["correctness"]["status"] != "passed" for candidate in (before, event)):
        return "correctness_not_passed"
    if before["entry"] != event["entry"] or before["pt_sha256"] != event["pt_sha256"]:
        return "operator_entry_or_pt_mismatch"
    environment = event["environment"]
    if not environment.get("device") or not environment.get("runtime"):
        return "environment_incomplete"
    if canonical_json(before["environment"]) != canonical_json(environment):
        return "device_or_runtime_mismatch"
    return None


def ingest(log: Path, root: Path, report: dict) -> dict:
    run, artifacts = _read_return(root)
    normalized = _normalize_report(root, report, artifacts)
    artifact_digest = hashlib.sha256(canonical_json(artifacts)).hexdigest()
    report_digest = hashlib.sha256(canonical_json(normalized)).hexdigest()
    event = {
        key: run.get(key)
        for key in (*PROVENANCE_KEYS, "run_id", "environment", "manifest_sha256", "parent_manifest_sha256")
    }
    event.update(
        normalized, type="return", artifacts=artifacts, artifact_sha256=artifact_digest,
        report_sha256=report_digest, missing_csv=[name for name in CSV_FILES if f"output/{name}" not in artifacts],
        effective_configs=run.get("effective_configs", []),
    )
    with _journal_lock(log):
        text, events = _read_journal(log)
        _check_identity(events, event)
        previous = _find_run(events, event["run_id"])
        if previous is not None:
            if previous["artifact_sha256"] != artifact_digest:
                raise ValueError(f"A different return already uses run ID {event['run_id']}")
            if previous["report_sha256"] != report_digest:
                raise ValueError(f"A different report already uses run ID {event['run_id']}")
            return previous
        proposal = _proposal(events, event["proposal_id"])
        event["comparison"] = _compare(events, event, proposal)
        return _write_event(log, text, events, event)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    append_parser = commands.add_parser("append", help="record analysis, suggestion or change")
    append_parser.add_argument("log", type=Path)
    append_parser.add_argument("--record", type=Path, required=True)
    ingest_parser = commands.add_parser("ingest", help="bind a profiling return and compare verified metrics")
    ingest_parser.add_argument("log", type=Path)
    ingest_parser.add_argument("root", type=Path)
    ingest_parser.add_argument("--report", type=Path, required=True)
    show_parser = commands.add_parser("show", help="read all numbered events as JSON")
    show_parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "append":
            result = append(args.log, _read_object(args.record))
        elif args.command == "ingest":
            result = ingest(args.log, args.root, _read_object(args.report))
        else:
            _, result = _read_journal(args.log)
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
