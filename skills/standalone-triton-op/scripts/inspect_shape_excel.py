"""Inspect Excel operator rows and build static, source-traceable benchmark cases.

The skill supplies the source-specific resolve(row) function at extraction time.
No workbook reader or resolver is imported by the standalone benchmark.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from pprint import pformat
import re
import runpy
import sys


XLSX_SCRIPTS = Path(__file__).resolve().parents[2] / "sglang-bench-from-xlsx" / "scripts"
ATTENTION = re.compile(
    r"(?:(?:gqa|mha|mqa|sparse|flash|paged|full|linear|scaled_dot_product|decode|extend|prefill)_)*"
    r"(?:attn|attention|mla|gqa|mha|mqa|gdn)"
    r"(?:_(?:decode|prefill|fwd|with_kvcache|chunk_delta|fused_recurrent))*"
)


def _load_sheets(path, matches, list_ops):
    # Reuse the standard-library reader and header parser, without plan_sheet's
    # model, environment and whole-run validation. Only extraction needs these.
    for name in ("read_workbook.py", "generate_bench.py"):
        if not (XLSX_SCRIPTS / name).is_file():
            raise ValueError(f"Missing {XLSX_SCRIPTS / name}. Install sglang-bench-from-xlsx "
                             "alongside standalone-triton-op for Excel inputs.")
    sys.path.insert(0, str(XLSX_SCRIPTS))
    try:
        api = runpy.run_path(str(XLSX_SCRIPTS / "generate_bench.py"))
    finally:
        sys.path.pop(0)
    for sheet in api["read_workbook"](path, include_details=True, operator_filter=matches, names_only=list_ops):
        # A CP shard's local shapes need not agree with the global chunk budget.
        facts = api["collect_facts"]({**sheet, "operators": []})
        values = {}
        for field in ("input_len", "output_len", "batch_size", "chunk_size", "tp", "page_size"):
            evidence = facts.get(field, [])
            choices = {item["value"] for item in evidence}
            if len(choices) == 1:
                values[field] = choices.pop()
            elif choices:
                cells = ", ".join(f"{item['cell']}={item['value']}" for item in evidence)
                sheet["errors"].append(f"Conflicting {field} in {cells}")
        sheet["parameters"] = values
        yield sheet


def _matches_target(op, target):
    """Resolve a family using operator identity, never the containing layer's name."""
    if not target:
        return True
    kind, name = op["op_type"].casefold(), op["op_name"].casefold()
    if target not in {"attention", "moe"}:
        return target in (kind, name)
    moe = "moe" in kind.split("_") or "moe" in name.split("_")
    if target == "moe":
        return moe
    if moe:
        return False
    # Explicit attention identifiers exclude preprocessing like attn_norm,
    # hc_pre_attn_fused, QKV projection and the sparse attention indexer.
    return any(ATTENTION.fullmatch(label) for label in (kind, name))


def _phase(sheet, op):
    stage = re.sub(r"[\s-]+", "_", op["stage"].casefold())
    # Only explicit time labels count. In particular, never read step numbers
    # from names like *_slice19, module numbers, PP stages or scenario tags.
    numbered = re.fullmatch(r"((?:prefill_)?chunk|(?:draft_|nextn_)?decode)_?(?:step_?)?(\d+)", stage)
    if numbered:
        stage = numbered[1]
    if stage in {"remainder", "remainer", "prefill_remainder", "prefill_remainer"}:
        phase = "prefill_remainder"
    elif stage in {"chunk", "prefill_chunk"}:
        phase = "prefill_chunk"
    elif "decode" in stage or "解码" in stage:
        phase = "draft_decode" if stage.startswith(("draft", "nextn")) else "decode"
    elif "prefill" in stage or "预填充" in stage:
        phase = "prefill"
    elif "decode" in sheet.casefold() or "解码" in sheet:
        phase = "decode"
    elif "prefill" in sheet.casefold() or "预填充" in sheet:
        phase = "prefill"
    else:
        phase = "other"
    return phase, int(numbered[2]) if numbered else None


def _row(sheet, op):
    location = f"{sheet['name']}!{op['shape_cell']} (row {op['row']})"
    if op.get("errors"):
        raise ValueError(f"{location}: " + ", ".join(op["errors"]))
    phase, step = _phase(sheet["name"], op)
    if "step" in op:
        value = op["step"].strip()
        if not value.isdecimal() or (step is not None and int(value) != step):
            raise ValueError(f"{location}: invalid or conflicting step {op['step_cell']}={value!r}")
        step = int(value)
    params = sheet["parameters"]
    context = None
    if phase in {"decode", "draft_decode"} and {"input_len", "output_len"} <= params.keys():
        context = params["input_len"] + params["output_len"] // 2
    return {**op, "sheet": sheet["name"], "phase": phase, "step": step, "context": context}


def _representatives(rows, parameters, decode_step_base):
    # A sheet can contain several modules with different schedules. Never drop
    # an operation just because a different module recorded more steps.
    def stream(row):
        return row["phase"], row["op_name"], row["op_type"], row["module"]

    groups = defaultdict(list)
    for row in rows:
        if row["phase"] in {"prefill", "prefill_chunk"} or (
            row["phase"] in {"decode", "draft_decode"} and _matches_target(row, "attention")
        ):
            groups[stream(row)].append(row)
    chosen = {}
    for identity, group in groups.items():
        steps = {row["step"] for row in group}
        if steps == {None}:
            continue
        phase, op_name, _, module = identity
        label = f"{group[0]['sheet']}!{group[0]['shape_cell']} {phase} {module}/{op_name}"
        if None in steps:
            missing = [row["row"] for row in group if row["step"] is None]
            raise ValueError(f"{label}: rows {missing} missing step among numbered steps")
        if phase.startswith("prefill"):
            chosen[identity] = sorted(steps)[(len(steps) - 1) // 2]
        else:
            if not parameters.get("output_len"):
                raise ValueError(f"{label}: need an unambiguous output_len to select decode step")
            # In SGLang step zero has already consumed the first generated token.
            target = parameters["output_len"] // 2 - 1 + decode_step_base
            if target not in steps:
                raise ValueError(f"{label}: midpoint step {target} not found in {sorted(steps)} "
                                 "(check --decode-step-base and output_len)")
            chosen[identity] = target
    return [row for row in rows if stream(row) not in chosen or row["step"] == chosen[stream(row)]]


def inspect_workbook(path, *, target=None, op_names=(), op_types=(), sheets=(), stages=(), modules=(),
                     decode_step_base=0, list_ops=False):
    """Require a target before parsing shapes. Name-only discovery never parses them."""
    if decode_step_base not in (0, 1):
        raise ValueError("decode_step_base must be 0 or 1")

    def exact(values):
        items = {values} if isinstance(values, str) else set(values)
        if any(not item.strip() for item in items):
            raise ValueError("Empty filter values are not allowed")
        return items

    target = (target or "").strip().casefold()
    sheets = exact(sheets)
    filters = {"op_name": exact(op_names), "op_type": exact(op_types),
               "stage": exact(stages), "module": exact(modules)}
    if not (target or filters["op_name"] or filters["op_type"] or list_ops):
        raise ValueError("Specify --target, --op-name or --op-type before reading shapes. "
                         "Use --list-ops for names only.")

    def matches(op):
        return ((not sheets or op["sheet"] in sheets) and _matches_target(op, target)
                and all(not allowed or op[key] in allowed for key, allowed in filters.items()))

    report = {"workbook": Path(path).name, "target": target or None,
              "filters": {k: sorted(v) for k, v in filters.items() if v}, "sheets": {}, "rows": []}
    for sheet in _load_sheets(path, matches, list_ops):
        name = sheet["name"]
        if sheets and name not in sheets:
            continue
        info = {k: sheet[k] for k in ("metadata", "parameters", "errors")}
        report["sheets"][name] = info
        operators = sheet["operators"]
        info["matched_rows"] = len(operators)
        if list_ops:
            counts = Counter((op["stage"], op["op_type"], op["op_name"]) for op in operators)
            info["operators"] = [
                {"stage": stage, "op_type": kind, "op_name": op, "count": n}
                for (stage, kind, op), n in counts.items()
            ]
            continue
        rows = [_row(sheet, op) for op in operators]
        selected = _representatives(rows, info["parameters"], decode_step_base)
        info["selected_rows"] = len(selected)
        report["rows"].extend(selected)
    if missing := sheets - report["sheets"].keys():
        raise ValueError(f"Unknown sheets: {sorted(missing)}")
    if not list_ops and not report["rows"]:
        errors = [f"{name}: {err}" for name, sheet in report["sheets"].items() for err in sheet["errors"]]
        raise ValueError("No matching operators. Check --list-ops. " + " ".join(errors[:5]))
    return report


def build_cases(report, resolve, *, custom_names=(), case_name=None):
    """Group by actual call parameters returned by a trusted, extraction-time resolver.

    resolve(row) returns a JSON object, or None for a confirmed no-work row.
    case_name(params) may supply readable operator-specific names.
    """
    grouped = {}
    used = set(custom_names)
    for row in report["rows"]:
        location = f"{row['sheet']}!{row['shape_cell']} ({row['op_name']})"
        try:
            params = resolve(row)
            if params is None:
                continue
            if not isinstance(params, dict) or not params:
                raise ValueError("expected a nonempty dict of resolved call parameters")
            key = json.dumps(params, sort_keys=True, allow_nan=False, separators=(",", ":"))
            snapshot = json.loads(key)
            if snapshot != params:
                raise ValueError("use JSON lists and string keys for call parameters")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{location}: {exc}") from exc
        if key not in grouped:
            name = case_name(params) if case_name else "case_" + sha256(key.encode()).hexdigest()[:12]
            if not isinstance(name, str) or not name.strip() or name in used:
                raise ValueError(f"{location}: invalid or duplicate case name {name!r}")
            used.add(name)
            grouped[key] = {"name": name, "params": snapshot, "sources": []}
        source = {k: row[k] for k in ("sheet", "row", "stage", "module", "op_name", "shape_cell",
                                      "dtype_cell", "step", "context")}
        grouped[key]["sources"].append(source)
    if not grouped:
        raise ValueError("No runnable cases for the selected Excel rows")
    return list(grouped.values())


def render_defaults(cases):
    """Return a Python literal for bench, without modifying any existing files."""
    defaults = {case["name"]: case["params"] for case in cases}
    return "DEFAULT_CASES = " + pformat(defaults, width=100, sort_dicts=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--target", help="attention, moe, or an exact Excel operator name/type")
    for field in ("op-name", "op-type", "sheet", "stage", "module"):
        parser.add_argument("--" + field, action="append", default=[], help="exact match, repeatable")
    parser.add_argument("--decode-step-base", type=int, choices=(0, 1), default=0)
    parser.add_argument("--list-ops", action="store_true", help="summarize names before selecting steps")
    parser.add_argument("--report", type=Path, help="Excel-only JSON, defaults to stdout")
    args = parser.parse_args()
    try:
        report = inspect_workbook(args.workbook, target=args.target, op_names=args.op_name, op_types=args.op_type,
                                  sheets=args.sheet, stages=args.stage, modules=args.module,
                                  decode_step_base=args.decode_step_base, list_ops=args.list_ops)
        output = json.dumps(report, ensure_ascii=False, indent=2)
        if args.report:
            if args.report.suffix.lower() != ".json" or args.report.name.lower() == "input_shapes.json":
                raise ValueError("Use a separate JSON report, e.g. excel_inputs.json")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.workbook}: {exc}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()
