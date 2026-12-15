"""Translate all matching decode dumps into a self-contained bench/tune case table."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re
import runpy


_INSPECTOR = Path(__file__).resolve().parents[2] / "standalone-triton-op/scripts/inspect_kernel_inputs.py"
_REQUIRED = ("batch", "context", "q_heads", "kv_heads", "Lk", "Lv", "cache_pages")
_DEFAULTS = dict(
    page_size=1, layout="token", q_dtype="bfloat16", kv_dtype="bfloat16",
    max_kv_splits=1, kv_splits=1, prefill_context=None, sm_scale=None, k_scale=1.0,
    v_scale=1.0, logit_cap=0.0, xai_temperature_len=-1, has_mla=False, use_pdl=False,
    enable_lean=None,
)
_DTYPES = {
    "bfloat16": "bf16", "float16": "f16", "float32": "f32",
    "float8_e4m3fn": "f8e4m3fn", "float8_e5m2": "f8e5m2",
}
_SUFFIXES = dict(
    page_size="ps", layout="", q_dtype="q", kv_dtype="kv", max_kv_splits="ms",
    kv_splits="s", prefill_context="pf", sm_scale="sm", k_scale="ks", v_scale="vs",
    logit_cap="cap", xai_temperature_len="temp", has_mla="mla", use_pdl="pdl", enable_lean="lean",
)


def _uniform(values):
    return values[0] if len(set(values)) == 1 else list(values)


def _effective(values):
    result = {**{k: values[k] for k in _REQUIRED}, **_DEFAULTS, **values}
    for field in ("context", "kv_splits"):
        if isinstance(result[field], (tuple, list)):
            if len(result[field]) != result["batch"]:
                raise ValueError(f"Expected one {field} per batch element")
            result[field] = _uniform(result[field])
    if result["sm_scale"] is None:
        result["sm_scale"] = result["Lk"] ** -0.5
    for field in ("sm_scale", "k_scale", "v_scale", "logit_cap"):
        if type(result[field]) not in (float, int) or not math.isfinite(result[field]):
            raise ValueError(f"Invalid {field}")
        result[field] = float(result[field])
    return result


def _identity(spec):
    # Old step tables sometimes specify a prefill even when no additional page
    # is allocated. In that case the synthetic allocator produces identical CSR.
    normalized = dict(spec)
    prefill = spec["prefill_context"]
    if prefill is not None:
        context = spec["context"]
        longest = max(context) if isinstance(context, list) else context
        pages = math.ceil(prefill / spec["page_size"])
        normalized["prefill_context"] = None if pages * spec["page_size"] >= longest else pages
    return json.dumps(normalized, sort_keys=True, allow_nan=False)


def _token(value):
    if isinstance(value, list):
        digest = hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[:12]
        return f"{min(value)}to{max(value)}_{digest}"
    if isinstance(value, bool):
        return str(int(value))
    return _DTYPES.get(value, str(value))


def _overrides(spec):
    defaults = {**_DEFAULTS, "sm_scale": spec["Lk"] ** -0.5}
    return {key: spec[key] for key in _SUFFIXES if spec[key] != defaults[key]}


def _name(spec):
    parts = [f"{label}_{_token(spec[key])}" for label, key in
             zip(("b", "ctx", "qh", "kvh", "lk", "lv", "cp"), _REQUIRED)]
    for key, value in _overrides(spec).items():
        label = _SUFFIXES[key]
        parts.append(f"{label}_{_token(value)}" if label else _token(value))
    return "-".join(parts)


def _available_name(spec, *tables):
    """A custom name can already use a generated spelling for a different case."""
    name = _name(spec)
    occupied = next((table[name] for table in tables if name in table), None)
    if occupied is None:
        return name
    for key, label in _SUFFIXES.items():
        if occupied[key] != spec[key] and key not in _overrides(spec):
            name += f"-{label or 'layout'}_{_token(spec[key])}"
            if not any(name in table for table in tables):
                return name
    name += "-" + hashlib.sha256(_identity(spec).encode()).hexdigest()[:12]
    if any(name in table for table in tables):
        raise ValueError(f"Case name collision with different parameters: {name}")
    return name


def _from_pt(inputs, raw, reader):
    def tensor(key, shape, dtype):
        data = inputs[key]
        if (data["shape"] != list(shape) or data["dtype"] != dtype
                or data["stride"] != reader["contiguous_stride"](shape)):
            raise ValueError(f"Cannot synthesize {key} with the recorded shape, dtype and strides")

    def integers(key, size, dtype):
        tensor(key, (size,), dtype)
        if "fill" in inputs[key] and type(inputs[key]["fill"]) is not int:
            raise ValueError(f"Non-integer {key}")
        return reader["integer_values"](inputs[key], raw.get(key))

    scalars = ("sm_scale", "k_scale", "v_scale", "logit_cap", "xai_temperature_len",
               "has_mla", "use_pdl", "enable_lean")
    optional = ("sinks", "score_mod", "aux_tensors")
    workspaces = ("lean_Mp", "lean_Lp", "lean_Op", "lean_locks")
    unknown = inputs.keys() - {
        "q", "k_buffer", "v_buffer", "o", "kv_indices", "kv_indptr", "attn_logits",
        "attn_lse", "num_kv_splits", "max_kv_splits", "page_size", *scalars, *optional, *workspaces,
    }
    if unknown:
        raise ValueError(f"Unsupported decode inputs {sorted(unknown)}")
    batch, heads, lk = inputs["q"]["shape"]
    lv = inputs["o"]["shape"][-1]
    page, max_splits = inputs.get("page_size", 1), inputs["max_kv_splits"]
    if type(page) is not int or type(max_splits) is not int:
        raise ValueError("Invalid page size or split count")
    q_dtype, kv_dtype = inputs["q"]["dtype"], inputs["k_buffer"]["dtype"]
    if q_dtype not in _DTYPES or kv_dtype not in _DTYPES:
        raise ValueError("Unsupported decode dtype")
    k, v = inputs["k_buffer"]["shape"], inputs["v_buffer"]["shape"]
    pages = k[0]
    if len(k) == 3 and page == 1:
        layout, kv_heads = "token", k[1]
        tensor("k_buffer", (pages, kv_heads, lk), kv_dtype)
        tensor("v_buffer", (pages, kv_heads, lv), kv_dtype)
    elif len(k) == len(v) == 4 and page > 1:
        hnd = k[2:] == [page, lk] and v == [pages, k[1], lv, page]
        nhd = k[1] == page and k[-1] == lk and v == [pages, page, k[2], lv]
        if hnd == nhd:
            raise ValueError("Ambiguous or unsupported KV layout")
        layout, kv_heads = ("hnd", k[1]) if hnd else ("nhd", k[2])
        tensor("k_buffer", k, kv_dtype)
        tensor("v_buffer", v, kv_dtype)
    else:
        raise ValueError("Unsupported KV layout")
    if min(batch, heads, kv_heads, lk, lv, pages, max_splits) <= 0 or heads % kv_heads:
        raise ValueError("Invalid decode dimensions")
    tensor("q", (batch, heads, lk), q_dtype)
    tensor("o", (batch, heads, lv), q_dtype)
    tensor("attn_logits", (batch, heads, max_splits, lv), "float32")
    tensor("attn_lse", (batch, heads, max_splits), "float32")
    ptr = integers("kv_indptr", batch + 1, "int32")
    indices = integers("kv_indices", ptr[-1], "int64")
    lengths = [b - a for a, b in zip(ptr, ptr[1:])]
    if ptr[0] != 0 or min(lengths) <= 0 or sum(math.ceil(n / page) for n in lengths) > pages:
        raise ValueError("Invalid CSR or insufficient capacity for synthetic pages")
    # The optimized page path assumes an aligned, contiguous run within each
    # page. Replacing a gather workload with a linear one would mask errors.
    for begin, end in zip(ptr, ptr[1:]):
        for start in range(begin, end, page):
            slot = indices[start]
            count = min(end - start, page)
            if (not 0 <= slot < pages * page or slot % page
                    or indices[start:start + count] != list(range(slot, slot + count))):
                raise ValueError("Cannot synthesize unaligned or non-linear KV pages")
    splits = integers("num_kv_splits", batch, "int32")
    if min(splits) < 1 or max(splits) > max_splits:
        raise ValueError("Invalid split counts")
    values = dict(batch=batch, context=_uniform(lengths), q_heads=heads, kv_heads=kv_heads,
                  Lk=lk, Lv=lv, cache_pages=pages, page_size=page, layout=layout, q_dtype=q_dtype,
                  kv_dtype=kv_dtype, kv_splits=_uniform(splits), max_kv_splits=max_splits)
    for key in scalars:
        if key in ("sm_scale", "k_scale", "v_scale") or key in inputs:
            value = inputs[key]
            if key == "enable_lean" and value is None:
                continue
            if key in ("has_mla", "use_pdl", "enable_lean") and type(value) is not bool:
                raise ValueError(f"Unsupported {key}")
            if key == "xai_temperature_len" and type(value) is not int:
                raise ValueError(f"Unsupported {key}")
            values[key] = value
    for key in optional:
        if inputs.get(key) is not None:
            raise ValueError(f"Cannot synthesize {key}")
    lean = [inputs.get(key) is not None for key in workspaces]
    if any(active != bool(values.get("enable_lean")) for active in lean):
        raise ValueError("Cannot synthesize the recorded Lean workspaces")
    return _effective(values)


def _read_inputs(source, entry):
    # Reuse the restricted torch.save metadata reader, never the profiling
    # workspace's own Python files or its power-of-two sampling export.
    reader = runpy.run_path(str(_INSPECTOR))
    for path in sorted((source / "inputs").rglob("*.pt")):
        try:
            if not path.resolve().is_relative_to(source.resolve()):
                raise ValueError("Input file escapes the baseline")
            with path.open("rb") as stream:
                func, inputs, raw = reader["read_pt"](stream)
                if func != entry:
                    continue
                spec = _from_pt(inputs, raw, reader)
                stream.seek(0)
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            yield spec, dict(path=path.relative_to(source).as_posix(), sha256=digest.hexdigest())
        except Exception as exc:
            raise ValueError(f"Cannot convert {path}: {exc}") from exc


def _literal(node, bindings):
    """Allow only literal case arguments and the old step table's arithmetic."""
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = _literal(node.left, bindings), _literal(node.right, bindings)
        return left + right if isinstance(node.op, ast.Add) else left - right
    if isinstance(node, ast.JoinedStr):
        return "".join(str(_literal(part.value if isinstance(part, ast.FormattedValue) else part, bindings))
                       for part in node.values)
    return ast.literal_eval(node)


def _read_table(node, fields, defaults):
    """Read the declarative subset of DecodeCase without importing the target."""
    result = {}

    def add(key, call, bindings):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "DecodeCase":
            raise ValueError("Expected a literal DecodeCase in the existing case table")
        name = _literal(key, bindings)
        if not isinstance(name, str) or name in result:
            raise ValueError(f"Invalid or duplicate case name {name!r}")
        args = dict(zip(fields, call.args))
        for item in call.keywords:
            if item.arg not in fields or item.arg in args:
                raise ValueError(f"Unsupported DecodeCase argument: {item.arg}")
            args[item.arg] = item.value
        if len(call.args) > len(fields) or not set(args) <= set(_REQUIRED) | set(_DEFAULTS):
            raise ValueError("Unsupported DecodeCase fields")
        result[name] = _effective({**defaults, **{k: _literal(v, bindings) for k, v in args.items()}})

    if isinstance(node, ast.Dict):
        for key, call in zip(node.keys, node.values):
            if key is None and isinstance(call, ast.Name) and call.id == "CUSTOM_CASES":
                continue
            add(key, call, {})
    elif isinstance(node, ast.DictComp) and len(node.generators) == 1:
        loop = node.generators[0]
        if loop.ifs or not isinstance(loop.target, ast.Name):
            raise ValueError("Unsupported comprehension in existing case table")
        for item in ast.literal_eval(loop.iter):
            add(node.key, node.value, {loop.target.id: item})
    else:
        raise ValueError("Expected a static DecodeCase mapping")
    return result


def _format_case(name, spec):
    parts = []
    for key, value in {**{k: spec[k] for k in _REQUIRED}, **_overrides(spec)}.items():
        if isinstance(value, list):
            value = tuple(value)
        parts.append(f"{key}={value!r}")
    return (f'    {json.dumps(name, ensure_ascii=False)}: DecodeCase(\n'
            f'        {", ".join(parts[:6])},\n'
            f'        {", ".join(parts[6:])},\n'
            '    ),\n')


_LIST = '''def list_cases() -> None:
    from dataclasses import fields

    for name, spec in CASES.items():
        values = {field.name: getattr(spec, field.name) for field in fields(spec)}
        if values.get("sm_scale") is None:
            values["sm_scale"] = spec.Lk ** -0.5
        print(name)
        params = [f"{key}={value}" for key, value in values.items()]
        while params:
            count = 3 if len(params) == 5 else 4
            print("    " + ", ".join(params[:count]))
            params = params[count:]'''


def _split_support(text):
    if "num_kv_splits=torch.tensor(split_counts," in text:
        return text
    replacements = {
        "    kv_splits: int = 1\n": "    kv_splits: int | tuple[int, ...] = 1\n",
        "    if not 1 <= spec.kv_splits <= spec.max_kv_splits:":
            "    split_counts = ((spec.kv_splits,) * spec.batch if isinstance(spec.kv_splits, int)\n"
            "                    else spec.kv_splits)\n"
            "    if len(split_counts) != spec.batch or not all(1 <= n <= spec.max_kv_splits for n in split_counts):",
        "num_kv_splits=torch.full((batch,), spec.kv_splits,":
            "num_kv_splits=torch.tensor(split_counts,",
    }
    for before, after in replacements.items():
        if before not in text:
            raise ValueError("Cannot adapt the existing input builder for per-request split counts")
        text = text.replace(before, after)
    return text


def _table_info(module):
    assignments = {}
    fields, defaults = [], {}
    for stmt in module.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == "DecodeCase":
            for field in stmt.body:
                if isinstance(field, ast.AnnAssign):
                    key = field.target.id
                    fields.append(key)
                    if field.value is not None:
                        defaults[key] = ast.literal_eval(field.value)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            target = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
            if isinstance(target, ast.Name) and target.id.endswith("CASES"):
                assignments[target.id] = stmt
    if "CASES" not in assignments or not set(_REQUIRED) <= set(fields):
        raise ValueError("Expected the standalone decode benchmark with DecodeCase and CASES")
    if any(_DEFAULTS.get(k) != v for k, v in defaults.items()):
        raise ValueError("Existing DecodeCase defaults differ from the input builder")
    return assignments, fields, defaults


def _merge(module, incremental, inputs):
    tables, fields, defaults = _table_info(module)
    table = tables.get("RECORDED_CASES") or tables.get("DEFAULT_CASES") or tables["CASES"]
    custom = _read_table(tables["CUSTOM_CASES"].value, fields, defaults) if "CUSTOM_CASES" in tables else {}
    old = _read_table(table.value, fields, defaults) if incremental else {}
    if old.keys() & custom.keys():
        raise ValueError("Duplicate custom and default case name")
    known = {_identity(spec): name for name, spec in custom.items()}
    initial, renames, new, added, sources = {}, {}, {}, {}, []
    for name, spec in old.items():
        final = _name(spec) if re.fullmatch(r"(?:group_\d+_b\d+_)?step_\d+", name) else name
        if final in custom or final in initial:
            raise ValueError(f"Case rename collides with {final}")
        if name != final:
            renames[name] = final
        initial[final] = spec
        known[_identity(spec)] = final
    for spec, source in inputs:
        identity = _identity(spec)
        if identity in known:
            name = known[identity]
        else:
            name = _available_name(spec, initial, custom, added)
            if not _overrides(spec).keys() <= set(fields):
                raise ValueError("Existing DecodeCase cannot represent input parameters")
            added[name] = spec
            known[identity] = name
        new[name] = initial.get(name, custom.get(name, spec))
        sources.append({**source, "case": name})
    if not sources:
        raise ValueError("No matching decode_attention_fwd input PT under inputs/")
    report = dict(old={**initial, **custom} if incremental else {}, new=new, sources=sources, renames=renames)
    return tables, table, initial, added, report


def _bench(text, incremental, inputs):
    tree = ast.parse(text)
    tables, table, initial, added, report = _merge(tree, incremental, inputs)
    lines = text.splitlines(keepends=True)
    edits = []
    start, end = table.lineno - 1, tables["CASES"].end_lineno
    # Only remove adjacent provenance comments belonging to the table.
    while start and lines[start - 1].lstrip().startswith("#") and re.search(
            r"record|\bstep\b|\bpt\b|xlsx|excel|dump", lines[start - 1], re.I):
        start -= 1
    already_standard = ("DEFAULT_CASES" in tables and table is tables["DEFAULT_CASES"]
                        and "CUSTOM_CASES" in tables)
    if incremental and isinstance(table.value, ast.Dict) and not report["renames"] and already_standard:
        if added:
            last = table.end_lineno - 1
            if lines[last].strip() == "}" and lines[last - 1].rstrip().endswith(","):
                edits.append((last, last, "".join(_format_case(k, v) for k, v in added.items())))
            else:
                body = "".join(_format_case(k, v) for k, v in {**initial, **added}.items())
                edits.append((table.lineno - 1, last + 1, "DEFAULT_CASES = {\n" + body + "}\n"))
    else:
        body = "".join(_format_case(k, v) for k, v in {**initial, **added}.items())
        block = "DEFAULT_CASES = {\n" + body + "}\n"
        combined = ("if DEFAULT_CASES.keys() & CUSTOM_CASES.keys():\n"
                    '    raise ValueError("Custom case names must differ from the default case names")\n'
                    "CASES = {**DEFAULT_CASES, **CUSTOM_CASES}\n")
        if "CUSTOM_CASES" not in tables:
            combined = "CUSTOM_CASES: dict[str, DecodeCase] = {}\n" + combined
        # Replace only the old table, its overlap check and the final union.
        # Retain the custom block, comments, and any unrelated helpers verbatim.
        if table is tables["CASES"]:
            edits.append((start, end, block + "\n" + combined))
        else:
            edits.append((start, table.end_lineno, block))
            for stmt in tree.body:
                if isinstance(stmt, ast.If) and table.end_lineno < stmt.lineno < end:
                    names = {node.id for node in ast.walk(stmt.test) if isinstance(node, ast.Name)}
                    if "CUSTOM_CASES" in names and names & {"RECORDED_CASES", "DEFAULT_CASES"}:
                        if stmt.orelse or len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Raise):
                            raise ValueError("Cannot safely update the custom case check")
                        edits.append((stmt.lineno - 1, stmt.end_lineno, ""))
            edits.append((tables["CASES"].lineno - 1, end, combined))
    old_list = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "list_cases"), None)
    if old_list:
        edits.append((old_list.lineno - 1, old_list.end_lineno, _LIST + "\n"))
    else:
        edits.append((end, end, "\n\n" + _LIST + "\n"))
    if not any(isinstance(n, ast.If) and "--list-cases" in ast.unparse(n.test) for n in tree.body):
        pos = old_list.end_lineno if old_list else end
        edits.append((pos, pos, '\n\nimport sys\nif __name__ == "__main__" and "--list-cases" in sys.argv:\n'
                                 '    list_cases()\n    raise SystemExit(0)\n'))
    for begin, finish, replacement in reversed(sorted(edits, key=lambda e: (e[0], e[1]))):
        lines[begin:finish] = [replacement]
    result = "".join(lines)
    if any(isinstance(s["kv_splits"], list) for s in report["new"].values()):
        result = _split_support(result)
    return result, report


def _tune(text, stem):
    text = text.replace("The recorded steps share one key: sequence lengths live in the CSR tensors.\n", "")
    tree = ast.parse(text)
    if any(isinstance(n, (ast.Assign, ast.AnnAssign)) and
           any(isinstance(t, ast.Name) and t.id == "CASES" for t in
               (n.targets if isinstance(n, ast.Assign) else [n.target])) for n in tree.body):
        raise ValueError("Expected tune to import the shared bench CASES")
    if not any(isinstance(n, ast.If) and "--list-cases" in ast.unparse(n.test) for n in tree.body):
        lines = text.splitlines(keepends=True)
        pos = 0
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) or (
                    isinstance(node, ast.ImportFrom) and node.module == "__future__"):
                pos = node.end_lineno
            else:
                break
        lines.insert(pos, f'''
import runpy
import sys
from pathlib import Path

if __name__ == "__main__" and "--list-cases" in sys.argv:
    runpy.run_path(str(Path(__file__).with_name("bench_{stem}.py")), run_name="__main__")

''')
        text = "".join(lines)
    return text


_CAPTURE = re.compile(
    r"(?i)\.pt\b|\bpt\b|_pt(?:_|\b)|\.xlsx?\b|excel|openpyxl|tritonx|torch\.load\(|"
    r"recordings?\b|recorded[ _](?:cases?|steps?|inputs?|dumps?)|TRITON_DUMP_DIR|inspect_kernel_inputs"
)


def _without_capture(text):
    """Prune unused input readers after the case table has become literal."""
    lines = text.splitlines(keepends=True)
    module = ast.parse(text)
    # A reader can reference an import or a path constant. Remove their
    # definitions only once all uses disappear, leaving live code for review.
    remaining = list(module.body)
    while True:
        loaded = {n.id for stmt in remaining for n in ast.walk(stmt)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        removed = []
        for stmt in remaining:
            if isinstance(stmt, ast.FunctionDef) and re.search(
                    r"read|case|load|replay|input|dump|capture", stmt.name, re.I):
                names = {stmt.name}
            elif isinstance(stmt, ast.Assign) and all(
                    isinstance(t, ast.Name) and re.search(r"pt|xlsx?|excel|input|dump|capture", t.id, re.I)
                    for t in stmt.targets):
                names = {t.id for t in stmt.targets}
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                names = {alias.asname or alias.name.split(".")[0] for alias in stmt.names}
            else:
                continue
            if names & loaded or "*" in names:
                continue
            start = min([stmt.lineno, *(node.lineno for node in getattr(stmt, "decorator_list", []))]) - 1
            segment = "".join(lines[start:stmt.end_lineno])
            if _CAPTURE.search(segment) or (
                    isinstance(stmt, (ast.Import, ast.ImportFrom)) and re.search(r"\bpandas\b", segment)):
                lines[start:stmt.end_lineno] = [""] * (stmt.end_lineno - start)
                removed.append(stmt)
        if not removed:
            break
        remaining = [stmt for stmt in remaining if stmt not in removed]
    doc = ast.get_docstring(module, clean=False)
    if doc and _CAPTURE.search(doc):
        node = module.body[0]
        cleaned = "\n".join(line for line in doc.splitlines() if not _CAPTURE.search(line))
        lines[node.lineno - 1:node.end_lineno] = [repr(cleaned) + "\n" if cleaned else ""]
    return "".join(line for line in lines if not (line.lstrip().startswith("#") and _CAPTURE.search(line)))


def prepare_cases(source: Path, dest: Path | None, stem: str, entry: str) -> tuple[bytes, bytes, dict]:
    """Prepare benchmark files in memory. Reports use final names, including overlaps."""
    if entry != "decode_attention_fwd":
        raise ValueError(f"Unsupported decode entry {entry}")

    def choose(prefix):
        name = f"{prefix}_{stem}.py"
        existing = dest is not None and (dest / name).is_file()
        data = ((dest if existing else source) / name).read_bytes()
        return data.decode("utf-8-sig").replace("\r\n", "\n"), existing, data

    def encode(text, original):
        if b"\r\n" in original:
            text = text.replace("\n", "\r\n")
        return text.encode("utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8")

    bench, incremental, raw_bench = choose("bench")
    tune, _, raw_tune = choose("tune")
    updated, report = _bench(bench, incremental, _read_inputs(source, entry))
    updated = _without_capture(updated)
    tuned = _without_capture(_tune(tune, stem))
    compile(updated, f"bench_{stem}.py", "exec")
    compile(tuned, f"tune_{stem}.py", "exec")
    return encode(updated, raw_bench), encode(tuned, raw_tune), report
