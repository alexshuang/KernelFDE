"""Record and compare profiling returns in an operator's Markdown journal."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys
import tempfile
from urllib.parse import quote


WORKSPACE_TOOLS = Path(__file__).resolve().parents[2] / "standalone-triton-op" / "scripts"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(WORKSPACE_TOOLS))
from profile_workspace import SAME_ROUND, config_directory, load_verified
import peak_analysis


TITLE = "# 优化日志\n"
EVENT_START = re.compile(
    r"^(?:## (?P<heading>[0-9a-f]{12}/[0-9]{4,})(?: (?P<label>(?:性能)?(?:分析|优化)))?[ \t]*"
    r"|<!-- kernelfde-event (?P<comment>[0-9a-f]{12}/[0-9]{4,}))$",
    re.MULTILINE,
)
SHA256 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[0-9a-f]{32}")
GIT_COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
REPLAY_CANDIDATE = re.compile(r"[a-z0-9][a-z0-9_-]*")
REPLAY_ALIAS = re.compile(r"[^/\\:\x00-\x1f]+-[0-9]{14}-reuse-[a-z0-9][a-z0-9_-]*")
CSV_FILES = ("summary.csv", "details.csv", "thread_trace.csv")
GUI_SUMMARY = "output/summary.csv"
DISPATCH_SUMMARY = re.compile(r"output/dispatch_summary(?:_trace[0-9]+_result[0-9]+)?\.csv")
IR_SUFFIXES = (".amdgcn", ".ttgir", ".llir")
TIME_TO_NS = {"ns": 1, "us": 1_000, "µs": 1_000, "μs": 1_000, "ms": 1_000_000, "s": 1_000_000_000}
TIME_SUFFIX = re.compile(r"(?:^|[\s(\[])(ns|us|µs|μs|ms|s)[)\]]?$")
NUMBER_CELL = re.compile(r"([+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*([^\d.,\s].*)?")
KERNEL_COLUMNS = ("function name", "kernel name", "kernel")
DURATION_COLUMN = re.compile(r"(?:kernel )?(?:duration|latency)(?:$|[\s(\[])")
METRIC_KEYS = ("source", "kernel", "launch", "protocol", "case", "name")
PROVENANCE_KEYS = (
    "operator", "entry", "build_sha256", "build_id", "code_sha256", "pt_sha256",
    "proposal_id", "comparison_run_id",
)
CASE_KEYS = ("input_shape_sha256", "case_sha256")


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


def _require_commit(value: object, label: str) -> str:
    if not isinstance(value, str) or not GIT_COMMIT.fullmatch(value):
        raise ValueError(f"{label} must be a full Git commit ID")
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


def _description(text: object, label: str = "text") -> str:
    value = _required_text(text, label).replace("\r\n", "\n").replace("\r", "\n")
    if EVENT_START.search(value):
        raise ValueError("Journal event headings are reserved for generated event IDs")
    return value


def _event_digest(event: dict) -> str:
    if "case_sha256" in event:
        return _require_digest(event["case_sha256"], "case_sha256")
    return _require_digest(event.get("build_sha256"), "build_sha256")


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".events.json")


def _validate_event(events: list[dict], event: dict) -> None:
    if event.get("type") not in ("analysis", "return", "suggestion", "change"):
        raise ValueError(f"Invalid journal event type: {event.get('type')}")
    if event.get("id") != f"{_event_digest(event)[:12]}/{len(events) + 1:04d}":
        raise ValueError(f"Invalid journal event ID: {event.get('id')}")
    _check_identity(events, event)
    if "replay" in event:
        replay = _object(event["replay"], "replay suggestion")
        alias = replay.get("alias")
        if (event["type"] != "suggestion" or event.get("proposal_id") != event["id"]
                or not isinstance(alias, str) or not REPLAY_ALIAS.fullmatch(alias)):
            raise ValueError(f"Invalid replay suggestion alias: {alias}")
        _require_digest(replay.get("baseline_manifest_sha256"), "replay baseline manifest SHA-256")
        _require_digest(replay.get("candidate_build_sha256"), "replay candidate build SHA-256")
        _require_commit(replay.get("candidate_commit"), "replay candidate commit")
        _require_commit(replay.get("carried_from"), "replay carried commit")
        if any(previous.get("replay", {}).get("alias") == alias for previous in events):
            raise ValueError(f"Conflicting replay suggestion alias: {alias}")


def _read_legacy(path: Path) -> tuple[list[dict], dict[str, str]]:
    if not path.exists():
        return [], {}
    text = path.read_text(encoding="utf-8-sig")
    markers = list(EVENT_START.finditer(text))
    if text[:markers[0].start() if markers else len(text)].strip() != TITLE.strip():
        raise ValueError(f"Unexpected journal header: {path}")
    events = []
    legacy_sections = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        section = text[marker.end():end].rstrip("\n")
        event_id = marker["heading"] or marker["comment"]
        if marker["comment"]:
            encoded, separator, suffix = section.rpartition("\n-->")
            if not separator or suffix:
                raise ValueError(f"Missing journal comment terminator: {event_id}")
        else:
            body, separator, encoded = section.rpartition("\n\n```json\n")
            if not separator or not encoded.endswith("\n```"):
                raise ValueError(f"Missing journal data block: {event_id}")
            encoded = encoded[:-4]
        event = _object(json.loads(encoded), event_id)
        if event_id != event.get("id"):
            raise ValueError(f"Invalid journal event ID: {event_id}")
        if marker["comment"] and event.get("type") != "suggestion":
            raise ValueError(f"Incorrect journal comment type: {event_id}")
        if marker["label"] is not None and marker["label"].removeprefix("性能") != _event_label(event):
            raise ValueError(f"Incorrect journal event label: {event_id}")
        _validate_event(events, event)
        if marker["heading"] and event["type"] != "suggestion" and body.strip("\n") != _event_body(event):
            legacy_sections[event_id] = body.strip("\n")
        events.append(event)
    return events, legacy_sections


def _read_journal(path: Path) -> tuple[list[dict], dict[str, str]]:
    sidecar = _sidecar(path)
    if not sidecar.exists():
        return _read_legacy(path)
    journal = _read_object(sidecar)
    entries = journal.get("events")
    if type(journal.get("schema_version")) is not int or journal["schema_version"] != 1 or not isinstance(entries, list):
        raise ValueError(f"Invalid optimization journal data: {sidecar}")
    events = []
    for entry in entries:
        event = _object(entry, "journal event")
        _validate_event(events, event)
        events.append(event)
    legacy_sections = _object(journal.get("legacy_sections", {}), "legacy journal sections")
    visible_ids = {event["id"] for event in events if event["type"] != "suggestion"}
    if any(event_id not in visible_ids or not isinstance(body, str) for event_id, body in legacy_sections.items()):
        raise ValueError(f"Invalid legacy journal section: {sidecar}")
    return events, legacy_sections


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


def _event_label(event: dict) -> str:
    return "优化" if event["type"] == "change" else "分析"


def _single_line(value: str) -> str:
    return " ".join(value.splitlines())


def _output_line(event: dict) -> str:
    return f"输出：{_single_line(event['output'])}"


def _literal_markdown(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#!<>|~&])", r"\\\1", _single_line(value))


def _native_option_changes(decision: dict) -> list[str]:
    hits = decision.get("native_config_hits", {})
    baseline = {(hit["kernel"], hit["key"]): hit["options"]
                for hit in hits.get("baseline", []) if hit.get("options")}
    rows = []
    for hit in hits.get("candidate", []):
        before = baseline.get((hit["kernel"], hit["key"]))
        after = hit.get("options")
        if before is None or after is None:
            continue
        changes = [f"{_literal_markdown(name)} {before.get(name, '缺省')} → {after.get(name, '缺省')}"
                   for name in sorted(before.keys() | after.keys()) if before.get(name) != after.get(name)]
        if changes:
            rows.append(f"- {_literal_markdown(hit['kernel'])} {_literal_markdown(hit['key'])} · {', '.join(changes)}")
    return rows


def _event_body(event: dict) -> str:
    if event["type"] == "change":
        sections = []
        if "parent" in event:
            sections.append(f"parent：{event['parent']}")
        sections.append(f"优化详情：{event['text']}")
        if "promotion" in event:
            promotion = event["promotion"]
            decision = promotion["decision"]
            origin = promotion.get("manual_origin")
            commit_label = "本轮重放实测提交" if origin is not None else "优化提交"
            sections.append(f"基线提交 `{promotion['baseline_commit']}` → {commit_label} `{promotion['proposal_commit']}`")
            if promotion["git_commit"] != promotion["proposal_commit"]:
                sections.append(f"设备实测提交 `{promotion['git_commit']}`")
            manual = promotion.get("manual", origin)
            if manual is not None:
                commits = []
                for commit in manual["commits"]:
                    message = commit["message"].strip()
                    subject = message.splitlines()[0].strip() if message else "空提交说明"
                    commits.append(f"- `{commit['sha']}` {_literal_markdown(subject)}")
                heading = f"手动候选复制自 `{manual['source_commit']}`，随后提交如下。"
                if origin is not None:
                    heading = f"重放源为手动提交 `{origin['original_git_commit']}`。{heading}"
                sections.append(heading + "\n\n" + "\n".join(commits))
                option_changes = _native_option_changes(decision)
                if option_changes:
                    sections.append("实测配置改动\n\n" + "\n".join(option_changes))
            rows = []
            for row in decision["benchmark"]:
                rows.append(f"- {_single_line(row['benchmark'])} #{row['occurrence']}  "
                            f"{row['baseline']} {row['baseline_unit']} → {row['candidate']} {row['candidate_unit']} "
                            f"（耗时变化 {float(row['latency_change_percent']):+.4g}%）")
            sections.append("\n".join(rows))
            evidence = f"{promotion['return']}/{promotion['summary_csv']}" if promotion.get("summary_csv") else promotion["return"]
            sections.append(f"复测证据 `{_single_line(evidence)}`\n\n"
                            f"基线运行 `{decision['comparison_run_id']}` → 入选运行 `{decision['run_id']}`")
        if "output" in event:
            sections.append(_output_line(event))
        return "\n\n".join(sections)

    sections = []
    durations = []
    for row in event.get("kernel_durations", ()):
        dispatch = f"（dispatch {_single_line(row['dispatch'])}）" if row.get("dispatch") else ""
        durations.append(f"- kernel {_single_line(row['kernel'])}{dispatch} duration {row['duration_us']:.12g} us")
    if durations:
        sections.append("\n".join(durations))

    comparison = event.get("comparison", {})
    if comparison.get("status") == "compared" and comparison.get("event_id"):
        speedups = []
        for metric in comparison["metrics"]:
            before = _elapsed_ns(metric["before"]) / 1000
            after = _elapsed_ns(metric["after"]) / 1000
            speedups.append(
                f"- {_single_line(metric['kernel'])} ({metric['source']}, {_single_line(metric['launch'])}) "
                f"{metric['speedup']:.4g}× ({before:.12g} → {after:.12g} us, "
                f"{-metric['decrease_pct']:+.4g}%)"
            )
        sections.append(f"speed-up（相比 {comparison['event_id']}）\n\n" + "\n".join(speedups))

    if "peak_analysis" in event:
        sections.append(peak_analysis.markdown(event["peak_analysis"]))
    sections.append(f"性能瓶颈分析：{event['text']}")
    if event.get("suggestions"):
        sections.append("优化建议\n\n" + "\n".join(f"- {_single_line(item)}" for item in event["suggestions"]))
    if "summary" in event:
        sections.append(f"总结：{event['summary']}")
    return "\n\n".join(sections)


def _atomic_text(path: Path, text: str) -> None:
    encoded = text.encode("utf-8")
    if path.exists() and path.read_bytes() == encoded:
        return
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _refresh_legacy_output(event: dict, body: str) -> str:
    if event["type"] != "change" or "output" not in event:
        return body
    line = _output_line(event)
    rendered, replacements = re.subn(r"^输出[：:].*$", lambda _: line, body, count=1, flags=re.MULTILINE)
    return rendered if replacements else "\n\n".join(part for part in (body, line) if part)


def _write_journal(log: Path, events: list[dict], legacy_sections: dict[str, str]) -> None:
    sidecar = _sidecar(log)
    sections = [TITLE.rstrip("\n"), f"[结构化记录]({quote(sidecar.name)})"]
    legacy_sections = {
        event["id"]: _refresh_legacy_output(event, legacy_sections[event["id"]])
        for event in events if event["id"] in legacy_sections
    }
    for event in events:
        if event["type"] != "suggestion":
            body = legacy_sections[event["id"]] if event["id"] in legacy_sections else _event_body(event)
            sections.append(f"## {event['id']} {_event_label(event)}\n\n{body}")
    data = {"schema_version": 1, "events": events}
    if legacy_sections:
        data["legacy_sections"] = legacy_sections
    _atomic_text(sidecar, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(log, "\n\n".join(sections) + "\n")


def _number_event(events: list[dict], event: dict) -> dict:
    event = dict(event, id=f"{_event_digest(event)[:12]}/{len(events) + 1:04d}")
    if event["type"] == "suggestion":
        event["proposal_id"] = event["id"]
    return event


def _write_event(log: Path, events: list[dict], legacy_sections: dict[str, str], event: dict) -> dict:
    event = _number_event(events, event)
    _write_journal(log, [*events, event], legacy_sections)
    return event


def record_replay_suggestions(log: Path, root: Path) -> list[dict]:
    """Register carried candidates from a built round before ingesting its returns."""
    descriptor = _read_object(_artifact(root, "round.json"))
    if type(descriptor.get("schema_version")) is not int or descriptor["schema_version"] != 1 or descriptor.get("phase") != "round":
        raise ValueError("Replay suggestions require a built optimization round")
    carried = _object(descriptor.get("carried_from", {}), "carried candidate commits")
    if not carried:
        return []
    round_id = descriptor.get("round_id")
    _required_text(round_id, "round ID")
    candidates = descriptor.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Replay suggestions require the round's candidate inventory")
    commits = _object(descriptor.get("case_commits"), "round case commits")
    baseline_commit = _require_commit(commits.get("baseline"), "baseline commit")
    baseline_digest = _sha256(_artifact(root, "baseline/profile-manifest.json"))
    baseline = load_verified(root / "baseline")
    if baseline.get("git_commit") != baseline_commit or baseline.get("proposal_id") is not None:
        raise ValueError("Replay suggestions require the round's sealed baseline")
    identity = {key: baseline[key] for key in ("operator", "build_sha256", *CASE_KEYS) if key in baseline}
    suggestions = []
    for name, carried_commit in sorted(carried.items()):
        if not REPLAY_CANDIDATE.fullmatch(name) or name not in candidates:
            raise ValueError(f"Invalid carried candidate: {name}")
        relative = f"candidates/{name}"
        _artifact(root, f"{relative}/profile-manifest.json")
        candidate = load_verified(root / relative)
        alias = f"{round_id}-reuse-{name}"
        candidate_commit = _require_commit(commits.get(name), "candidate commit")
        _require_commit(carried_commit, "carried commit")
        if (candidate.get("proposal_id") != alias or candidate.get("git_commit") != candidate_commit
                or candidate.get("comparison_run_id") != SAME_ROUND
                or candidate.get("parent_manifest_sha256") != baseline_digest
                or candidate.get("parent_git_commit") != baseline_commit
                or any(candidate.get(key) != baseline.get(key) for key in ("operator", "entry", "pt_sha256"))):
            raise ValueError(f"Replay candidate does not match the round manifest: {name}")
        suggestions.append(dict(identity, type="suggestion", text=f"复测 {name}，沿用上一轮提交 {carried_commit}。",
                                replay={"alias": alias, "carried_from": carried_commit,
                                        "baseline_manifest_sha256": baseline_digest,
                                        "candidate_build_sha256": candidate["build_sha256"],
                                        "candidate_commit": candidate_commit}))

    with _journal_lock(log):
        events, legacy_sections = _read_journal(log)
        replays = {event["replay"]["alias"]: event for event in events if "replay" in event}
        before_count = len(events)
        registered = []
        for suggestion in suggestions:
            alias = suggestion["replay"]["alias"]
            existing = replays.get(alias)
            if existing is not None:
                if existing != dict(suggestion, id=existing["id"], proposal_id=existing["id"]):
                    raise ValueError(f"Conflicting replay suggestion alias: {alias}")
                registered.append(existing)
            else:
                event = _number_event(events, suggestion)
                _validate_event(events, event)
                events.append(event)
                registered.append(event)
        if len(events) != before_count:
            _write_journal(log, events, legacy_sections)
        return registered


def _manual_history(value: object, head: str) -> dict:
    manual = _object(value, "Manual candidate provenance")
    _require_commit(manual.get("source_commit"), "manual candidate source commit")
    commits = manual.get("commits")
    if not isinstance(commits, list) or not commits:
        raise ValueError("A manual candidate requires its ordered commit history")
    for commit in commits:
        _require_commit(_object(commit, "manual candidate commit").get("sha"), "manual candidate commit")
        if not isinstance(commit.get("message"), str):
            raise ValueError("A manual candidate commit requires its original message")
    if commits[-1]["sha"] != head:
        raise ValueError("The latest manual commit must match the recorded HEAD")
    return manual


def _manual_promotion_detail(manual: dict, *, replay: bool) -> str:
    descriptions = []
    baseline_label = "相对原轮次基线的净改动" if replay else "相对本轮基线的净改动"
    for field, label in (("files_manual", "相对复制源的净改动"), ("files_inherited", "保留的继承改动"),
                         ("files_total", baseline_label)):
        paths = manual.get(field, [])
        if not isinstance(paths, list) or any(not isinstance(path, str) or not path for path in paths):
            raise ValueError(f"Invalid manual candidate file inventory: {field}")
        if field == "files_total" and paths == manual.get("files_manual"):
            continue
        if paths:
            descriptions.append(f"{label}涉及 {', '.join(map(_literal_markdown, paths))}。")
        elif field == "files_manual" and field in manual:
            descriptions.append("手动提交后的文件内容与复制源一致。")
    if replay:
        return "重放已验证的手动改动。" + ("原候选" + "".join(descriptions) if descriptions else "")
    return "".join(descriptions) or "按手动候选最终提交记录本轮实测。"


def record_promotion(log: Path, manifest: dict, promotion: dict, detail: str | None = None) -> dict:
    """Keep the exact measured transition with the optimization's original commit."""
    event = {key: manifest[key] for key in ("operator", "build_sha256", *CASE_KEYS) if key in manifest}
    decision = promotion["decision"]
    if not decision.get("eligible") or not decision.get("benchmark") or not RUN_ID.fullmatch(decision["run_id"]):
        raise ValueError("A promoted baseline requires a verified benchmark run")
    replay = "manual_origin" in promotion
    if replay or "manual" in promotion:
        if promotion["git_commit"] != promotion["proposal_commit"]:
            raise ValueError("The manual proposal must match the measured commit")
        if replay:
            origin = _object(promotion["manual_origin"], "Manual replay provenance")
            head = _require_commit(origin.get("original_git_commit"), "original manual commit")
            manual = _manual_history(origin, head)
        else:
            manual = _manual_history(promotion["manual"], promotion["git_commit"])
        fallback = _manual_promotion_detail(manual, replay=replay)
        if detail is None:
            detail = fallback
    event.update(type="change", text=_description(detail), promotion=promotion)
    with _journal_lock(log):
        events, legacy_sections = _read_journal(log)
        _check_identity(events, event)
        for previous in events:
            existing = previous.get("promotion")
            if existing is not None and existing["decision"]["run_id"] == decision["run_id"]:
                return previous
        return _write_event(log, events, legacy_sections, event)


def migrate(log: Path) -> list[dict]:
    """Move legacy event blocks to the sidecar or rebuild its Markdown view."""
    if not log.exists() and not _sidecar(log).exists():
        raise FileNotFoundError(log)
    with _journal_lock(log):
        events, legacy_sections = _read_journal(log)
        _write_journal(log, events, legacy_sections)
    return events


def _check_identity(events: list[dict], event: dict) -> None:
    _required_text(event.get("operator"), "operator")
    digest = _require_digest(event.get("build_sha256"), "build_sha256")
    if events and events[0]["operator"] != event["operator"]:
        raise ValueError("Operator differs from this journal")
    if any(previous["build_sha256"][:12] == digest[:12] and previous["build_sha256"] != digest for previous in events):
        raise ValueError(f"Short build ID collision: {digest[:12]}")
    display_digest = _event_digest(event)
    for previous in events:
        previous_display_digest = _event_digest(previous)
        if previous_display_digest[:12] == display_digest[:12] and previous_display_digest != display_digest:
            raise ValueError(f"Short journal ID collision: {display_digest[:12]}")


def _find_run(events: list[dict], run_id: str | None) -> dict | None:
    return next((event for event in events if event["type"] == "return" and event["run_id"] == run_id), None)


def _analysis_reference(events: list[dict], run: dict, preferred: str | None = None) -> str:
    analyses = [event["id"] for event in events if event["type"] == "analysis" and event.get("run_id") == run["run_id"]]
    if preferred in analyses:
        return preferred
    return analyses[-1] if analyses else run["id"]


def _adopt_case(event: dict, run: dict) -> None:
    for key in CASE_KEYS:
        if key in run:
            if key in event and event[key] != run[key]:
                raise ValueError(f"The run does not match this event's {key}")
            event[key] = run[key]


def _proposal(events: list[dict], proposal_id: str | None) -> dict | None:
    if proposal_id is None:
        return None
    proposal = next((event for event in events if event["type"] == "suggestion"
                     and proposal_id in (event["id"], event.get("replay", {}).get("alias"))), None)
    if proposal is None:
        raise ValueError(f"Unknown suggestion event: {proposal_id}")
    return proposal


def append(log: Path, record: dict, summary: Path | None = None) -> dict:
    kind = record.get("type")
    if kind not in ("analysis", "suggestion", "change"):
        raise ValueError("append accepts analysis, suggestion or change records")
    keys = ("operator", "build_sha256", "proposal_id", "comparison_run_id", "run_id", "evidence", "parent", *CASE_KEYS)
    event = {key: record[key] for key in keys if key in record}
    event.update(type=kind, text=_description(record.get("text")))
    if kind == "analysis":
        if "summary" in record:
            event["summary"] = _description(record["summary"], "summary")
        if "suggestions" in record:
            if not isinstance(record["suggestions"], list):
                raise ValueError("suggestions must be a list of proposed changes")
            event["suggestions"] = [_description(item, "suggestion") for item in record["suggestions"]]
    if "output" in record:
        if kind != "change":
            raise ValueError("An output artifact belongs to a candidate change")
        event["output"] = _required_text(record["output"], "output")
        if PureWindowsPath(event["output"]).suffix.lower() == ".zip":
            raise ValueError("The optimization output must be a candidate directory")
    if summary is not None:
        if kind != "analysis" or event.get("run_id") is not None:
            raise ValueError("An external summary belongs to an analysis without a recorded run")
        event["kernel_durations"] = _summary_durations(summary)
        event["summary_sha256"] = _sha256(summary)
    with _journal_lock(log):
        events, legacy_sections = _read_journal(log)
        if kind == "suggestion" and event.get("proposal_id") is not None:
            raise ValueError("A suggestion's proposal ID is assigned by the journal")
        if kind == "change" and event.get("proposal_id") is None:
            raise ValueError("A candidate change needs a suggestion event ID")
        proposal = _proposal(events, event.get("proposal_id"))
        if "parent" in event and not any(previous["id"] == event["parent"] for previous in events):
            raise ValueError(f"Unknown journal parent: {event['parent']}")
        if kind == "change":
            if event.get("build_sha256") == proposal["build_sha256"]:
                raise ValueError("An optimization entry requires changed operator source")
            if "replay" in proposal and event.get("build_sha256") != proposal["replay"]["candidate_build_sha256"]:
                raise ValueError("The change does not match its replay suggestion's candidate build")
            if "parent" not in event:
                baseline = _find_run(events, proposal.get("comparison_run_id"))
                event["parent"] = proposal.get("parent") or (baseline or proposal)["id"]
        if event.get("run_id") is not None:
            run = _find_run(events, event["run_id"])
            if run is None or run["build_sha256"] != event.get("build_sha256"):
                raise ValueError("The run does not match this event's build")
            _adopt_case(event, run)
            if kind == "analysis":
                event["kernel_durations"] = run.get("kernel_durations", _durations_from_metrics(run["metrics"]))
                if "peak_analysis" in run:
                    event["peak_analysis"] = run["peak_analysis"]
                comparison = dict(run["comparison"])
                baseline = _find_run(events, run["comparison_run_id"])
                if comparison["status"] == "compared" and baseline is not None:
                    comparison["event_id"] = _analysis_reference(events, baseline, event.get("parent"))
                event["comparison"] = comparison
        if kind == "suggestion" and event.get("comparison_run_id") is not None:
            before = _find_run(events, event["comparison_run_id"])
            if before is None or before["build_sha256"] != event.get("build_sha256"):
                raise ValueError("The suggestion's baseline run does not match its build")
            _adopt_case(event, before)
        _check_identity(events, event)
        return _write_event(log, events, legacy_sections, event)


def _read_return(root: Path) -> tuple[dict, dict[str, str]]:
    manifest = load_verified(root)
    run_path = _artifact(root, "output/profile-run.json")
    run = _read_object(run_path)
    run_id = run.get("run_id")
    if run.get("schema_version") != 1 or not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid profile run schema or run ID")
    for key in PROVENANCE_KEYS:
        if key == "comparison_run_id" and manifest.get(key) == SAME_ROUND:
            comparison_run = run.get(key)
            if comparison_run is not None and (
                not isinstance(comparison_run, str) or not RUN_ID.fullmatch(comparison_run) or comparison_run == run_id
            ):
                raise ValueError("Invalid same-round baseline run ID")
            continue
        if run.get(key) != manifest.get(key):
            raise ValueError(f"Profile run does not match the workspace: {key}")
    if run.get("manifest_sha256") != _sha256(_artifact(root, "profile-manifest.json")):
        raise ValueError("Profile run does not match the workspace manifest digest")
    for key in CASE_KEYS:
        if run.get(key) is not None and run[key] != manifest.get(key):
            raise ValueError(f"Profile run does not match the workspace: {key}")
        if manifest.get(key) is not None:
            run[key] = _require_digest(manifest[key], key)
    parent_sha256 = manifest.get("parent_manifest_sha256")
    if parent_sha256 is not None:
        _require_digest(parent_sha256, "parent_manifest_sha256")
    run["parent_manifest_sha256"] = parent_sha256
    run["git_commit"] = manifest.get("git_commit")
    if "manual" in manifest:
        if parent_sha256 is None or manifest.get("comparison_run_id") != SAME_ROUND:
            raise ValueError("A manual candidate requires a manifest-bound same-round baseline")
        run["manual"] = _manual_history(manifest["manual"], run["git_commit"])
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
        if not path.startswith(("output/configs/", "output/config/")) or not path.endswith(".json") or path in configs:
            raise ValueError(f"Invalid effective configuration path: {path}")
        configs[path] = _require_digest(config.get("sha256"), path)
    config_directory(path.removeprefix("output/") for path in configs)
    artifact_digests = {path: _sha256(_artifact(root, path)) for path in sorted(paths | configs.keys())}
    if any(artifact_digests[path] != digest for path, digest in configs.items()):
        raise ValueError("Effective configuration differs from the stamped profiling run")
    return run, artifact_digests


def _csv_rows(path: Path, indices: set[int] | None = None, delimiter: str | None = None) -> dict[int, list[str]]:
    with path.open("rb") as stream:
        prefix = stream.read(2)
    encodings = ("utf-16",) if prefix in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "gb18030")
    last_index = max(indices) if indices is not None else None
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
                    if indices is None or index in indices:
                        rows[index] = [cell.strip() for cell in row]
                    if index == last_index:
                        return rows
                if last_index is None:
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
    path = _artifact(root, evidence["path"])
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


def _evidence_file(root: Path, path: str, artifacts: dict[str, str], *, benchmark=False) -> None:
    profile_evidence = (
        path.startswith("output/")
        and path not in {"output/profile-run.json", *(f"output/{name}" for name in CSV_FILES)}
        and path.endswith((".csv", ".json", ".log", ".txt"))
    )
    benchmark_csv = benchmark and path.startswith("perf_out/") and path.endswith(".csv")
    if not (profile_evidence or benchmark_csv):
        raise ValueError("Evidence must cite a file under output/ or a benchmark CSV under perf_out/")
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
        if DISPATCH_SUMMARY.fullmatch(path):
            _evidence_file(root, path, artifacts)
        elif path != GUI_SUMMARY or path not in artifacts:
            raise ValueError("An XCompute metric must cite a dispatch summary or output/summary.csv")
        evidence["csv_value"] = _xcompute_evidence(root, evidence, metric)
    elif metric["source"] == "benchmark":
        _evidence_file(root, path, artifacts, benchmark=True)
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


def _durations_from_metrics(metrics: Sequence[dict]) -> list[dict]:
    result = []
    for metric in metrics:
        if metric["source"] != "xcompute" or not DURATION_COLUMN.match(metric["name"].lower()):
            continue
        duration = _elapsed_ns(metric)
        if duration is not None:
            result.append({
                "kernel": metric["kernel"], "row": metric["evidence"]["row"],
                "duration_us": duration / 1000,
            })
    return result


def _summary_durations(path: Path, metrics: Sequence[dict] = ()) -> list[dict]:
    summaries = {row["row"]: row for row in _durations_from_metrics(metrics)}
    rows = _csv_rows(path)
    if not rows:
        return list(summaries.values())
    header = [column.lower() for column in rows.pop(1)]
    kernel = next((header.index(name) for name in KERNEL_COLUMNS if name in header), None)
    duration = next((index for index, name in enumerate(header) if DURATION_COLUMN.match(name)), None)
    if kernel is None or duration is None:
        return list(summaries.values())
    units = next((header.index(name) for name in ("unit", "units") if name in header), None)
    dispatch = header.index("dispatch id") if "dispatch id" in header else None
    xcd = header.index("xcd") if "xcd" in header else None
    for number, row in rows.items():
        if len(row) <= max(kernel, duration) or not row[kernel]:
            continue
        cell = NUMBER_CELL.fullmatch(row[duration])
        if cell is None:
            continue
        labels = [header[duration], cell[2] or ""]
        if units is not None and units < len(row):
            labels.append(row[units])
        times = {TIME_TO_NS[match[1]] for label in labels if (match := TIME_SUFFIX.search(label.lower()))}
        if len(times) != 1:
            continue
        value = float(cell[1].replace(",", "")) * times.pop() / 1000
        if math.isfinite(value) and value > 0:
            summaries[number] = {"row": number, "kernel": row[kernel], "duration_us": value}
            if dispatch is not None and dispatch < len(row):
                summaries[number]["dispatch"] = row[dispatch]
            if xcd is not None and xcd < len(row):
                summaries[number]["xcd"] = row[xcd]
    return [summaries[number] for number in sorted(summaries)]


def _record_durations(root: Path, event: dict) -> None:
    by_path = {}
    for metric in event["metrics"]:
        if metric["source"] == "xcompute":
            by_path.setdefault(metric["evidence"]["path"], []).append(metric)
    paths = sorted(path for path in by_path if DISPATCH_SUMMARY.fullmatch(path))
    if not paths and GUI_SUMMARY in event["artifacts"]:
        paths = [GUI_SUMMARY]
    if not paths:
        return
    durations = []
    errors = []
    for path in paths:
        metrics = by_path.get(path, [])
        try:
            rows = _summary_durations(_artifact(root, path), metrics)
        except ValueError as error:
            rows = _durations_from_metrics(metrics)
            errors.append(str(error))
        durations.extend(dict(row, path=path) if len(paths) > 1 else row for row in rows)
    event["kernel_durations"] = durations
    if errors:
        event["summary_error"] = "\n".join(errors)


def _compare(events: list[dict], event: dict, proposal: dict | None) -> dict:
    before_id = event["comparison_run_id"]
    if before_id is None and proposal is None and "manual" not in event:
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
    return {"status": "compared", "event_id": _analysis_reference(events, before), "metrics": changes}


def _incomparability(before: dict | None, event: dict, proposal: dict | None) -> str | None:
    if before is None:
        return "comparison_run_missing"
    parent_sha256 = event["parent_manifest_sha256"]
    if parent_sha256 is not None and parent_sha256 != before["manifest_sha256"]:
        return "comparison_manifest_mismatch"
    if proposal is not None:
        if "replay" in proposal:
            if (before["build_sha256"] != proposal["build_sha256"]
                    or before["manifest_sha256"] != proposal["replay"]["baseline_manifest_sha256"]):
                return "comparison_run_outside_suggestion"
        elif before["proposal_id"] != proposal["id"]:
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
    event = {
        key: run.get(key)
        for key in (*PROVENANCE_KEYS, "run_id", "environment", "manifest_sha256", "parent_manifest_sha256")
    }
    event.update({key: run[key] for key in CASE_KEYS if run.get(key) is not None})
    if "manual" in run:
        event["manual"] = run["manual"]
    event.update(
        normalized, type="return", artifacts=artifacts,
        missing_csv=[name for name in CSV_FILES if f"output/{name}" not in artifacts],
        effective_configs=run.get("effective_configs", []),
    )
    _record_durations(root, event)
    # Older deliveries have no reference file. New timed returns must account for
    # each dispatch, even if the only defensible result is an explicit evidence gap.
    if event.get("kernel_durations") and "performance" not in report and (
        (root / "output/hardware-peaks.json").is_file()
        or (peak_analysis.reference_root(root) / "hardware-peaks.json").is_file()
    ):
        raise ValueError("Add report.performance for each dispatch (use empty work and explain missing evidence if needed)")
    if "performance" in report:
        def counters(path):
            _evidence_file(root, path, artifacts)
            return list(_csv_rows(_artifact(root, path), delimiter=",").values())

        event["peak_analysis"] = peak_analysis.analyze(
            root, run, event.get("kernel_durations", []), report["performance"], counters)
        normalized["peak_analysis"] = event["peak_analysis"]
    artifact_digest = hashlib.sha256(canonical_json(artifacts)).hexdigest()
    report_digest = hashlib.sha256(canonical_json(normalized)).hexdigest()
    event.update(artifact_sha256=artifact_digest, report_sha256=report_digest)
    with _journal_lock(log):
        events, legacy_sections = _read_journal(log)
        _check_identity(events, event)
        proposal = None if "manual" in event else _proposal(events, event["proposal_id"])
        if proposal is not None and (replay := proposal.get("replay")) is not None:
            if (event["proposal_id"] != replay["alias"] or run["git_commit"] != replay["candidate_commit"]
                    or event["build_sha256"] != replay["candidate_build_sha256"]
                    or event["parent_manifest_sha256"] != replay["baseline_manifest_sha256"]):
                raise ValueError("The return does not match its registered replay suggestion")
        previous = _find_run(events, event["run_id"])
        if previous is not None:
            if previous["artifact_sha256"] != artifact_digest:
                raise ValueError(f"A different return already uses run ID {event['run_id']}")
            if previous["report_sha256"] != report_digest:
                raise ValueError(f"A different report already uses run ID {event['run_id']}")
            _write_journal(log, events, legacy_sections)
            return previous
        event["comparison"] = _compare(events, event, proposal)
        return _write_event(log, events, legacy_sections, event)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    append_parser = commands.add_parser("append", help="record analysis, suggestion or change")
    append_parser.add_argument("log", type=Path)
    append_parser.add_argument("--record", type=Path, required=True)
    append_parser.add_argument("--summary", type=Path, help="read kernel durations for an unbound analysis")
    ingest_parser = commands.add_parser("ingest", help="bind a profiling return and compare verified metrics")
    ingest_parser.add_argument("log", type=Path)
    ingest_parser.add_argument("root", type=Path)
    ingest_parser.add_argument("--report", type=Path, required=True)
    replay_parser = commands.add_parser("record-replays", help="register carried candidates from a built round")
    replay_parser.add_argument("log", type=Path)
    replay_parser.add_argument("root", type=Path)
    show_parser = commands.add_parser("show", help="read all numbered events as JSON")
    show_parser.add_argument("log", type=Path)
    migrate_parser = commands.add_parser("migrate", help="move legacy events into the sidecar and render Markdown")
    migrate_parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "append":
            result = append(args.log, _read_object(args.record), args.summary)
        elif args.command == "ingest":
            result = ingest(args.log, args.root, _read_object(args.report))
        elif args.command == "record-replays":
            result = record_replay_suggestions(args.log, args.root)
        elif args.command == "migrate":
            result = migrate(args.log)
        else:
            result, _ = _read_journal(args.log)
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
