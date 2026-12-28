"""Multi-scenario model tabs. Keep the operator-row XLSX reader independent."""
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from read_workbook import (WORKBOOK_PART, RELATIONSHIPS_PART, WorkbookError, HEADER_ALIASES,
                           _cell_value, _part_path, _worksheet_rows, _vertical_merges,
                           _header_label, REQUIRED_HEADERS)
import sizes_glm
import sizes_hy4
import sizes_v4


# Fixed adapters only. Never import a name or execute an expression from Excel.
MODELS = {
    "ds-channel-fp8 size": ("ds_channel_fp8", "v4", r"deepseek[- ]v4\.1.*channel\s*fp8"),
    "ds-mxfp4 size": ("ds_mxfp4", "v4", r"deepseek[- ]v4\.1.*mxfp4"),
    "glm-5.3 size": ("glm_5_3", "glm", r"glm[- ]5\.3"),
    "hy4 size": ("hy4", "hy4", r"\bhy4\b"),
}


def _rows(xml, shared):
    # Merged cells retain their anchor. A blank shared-string reference is
    # formatting left by the workbook writer, not an index into the SST.
    rows = {}
    for i, cells in _worksheet_rows(xml).items():
        values = {}
        for col, c in cells.items():
            if c.get("t") == "s" and not c.findtext("{*}v", "").strip():
                continue
            try:
                value = _cell_value(c, shared).strip()
            except ValueError as exc:
                raise WorkbookError(f"{col}{i}: {exc}") from exc
            if value:
                values[col] = value
        if values:
            rows[i] = values
    for col, first, last in _vertical_merges(xml):
        anchor = rows.get(first, {}).get(col)
        if anchor:
            for i, vals in rows.items():
                if first < i <= last:
                    vals.setdefault(col, anchor)
    return rows


def read_size_tables(path):
    """Return None for legacy books, including legacy sheets with similar names."""
    with ZipFile(path) as archive:
        entries = ET.fromstring(archive.read(WORKBOOK_PART)).findall("{*}sheets/{*}sheet")
        tabs = [(s, MODELS.get(" ".join(s.get("name", "").lower().split()))) for s in entries]
        if not any(model for _, model in tabs):
            return None
        rels = ET.fromstring(archive.read(RELATIONSHIPS_PART))
        parts = {r.get("Id"): (r.get("Type", ""), _part_path(r.get("Target")))
                 for r in rels.findall("{*}Relationship")
                 if r.get("TargetMode") != "External" and r.get("Target")}
        shared = next((ET.fromstring(archive.read(part)).findall("{*}si")
                       for kind, part in parts.values() if kind.endswith("/sharedStrings")), [])
        tables = []
        for sheet, model in tabs:
            if not model:
                continue
            name = sheet.get("name")
            rid = next((v for k, v in sheet.items() if k.endswith("}id")), None)
            kind, part = parts.get(rid, ("", ""))
            if not kind.endswith("/worksheet"):
                raise WorkbookError(f"{name}: missing worksheet relationship")
            rows = _rows(ET.fromstring(archive.read(part)), shared)
            if any(REQUIRED_HEADERS <= {HEADER_ALIASES.get(_header_label(s)) for s in row.values()}
                   for row in rows.values()):
                return None
            header = " ".join(" ".join(v.values()) for v in list(rows.values())[:8])
            if "部署" not in header or not re.search("Attention|预填充|Prefill", header, re.I):
                return None
            if not re.search(model[2], header, re.I):
                raise WorkbookError(f"{name}: model description conflicts with worksheet name")
            tables.append((name, model[0], model[1], rows))
        return tables


def _cases(family, rows, variant):
    return {"glm": sizes_glm, "hy4": sizes_hy4, "v4": sizes_v4}[family].cases(rows, variant)


def _normalize(record, family, variant, model, rank, groups):
    c = dict(record)
    prefill = c["phase"] == "prefill"
    c.update(format="sizes", variant=variant, model=model, rank=rank, pp_stage=0,
             family=family, stage="prefill" if prefill else "decode", derived=False)
    defaults = dict(dtype="bfloat16", kv_dtype="fp8_e4m3", output_len=1024,
                    speculative="dspark" if family == "v4" else "eagle",
                    draft_topk=1, substeps=1, differences=[], ops=[], previous_op=None,
                    page_size_source="worksheet", attention_row=c["row"], targets=[c["row"]],
                    op_type="attention", op_name="sparse_attention",
                    layout="absorbed_mla" if family != "v4" else "shared_kv",
                    mem_fraction_static=None, accept_probability=None)
    for key, value in defaults.items():
        c.setdefault(key, value)
    if prefill:
        q, p = c["query_lens"], c["prefix_lens"]
        pos = c.setdefault("position_lens", list(p))
        if not q or len(q) != len(p) or len(q) != len(pos) or min(q) < 1 or min(p + pos) < 0:
            raise WorkbookError(f"{c['shape_cell']}: inconsistent per-request prefill lengths")
        c.update(batch=len(q), q_len=max(q), chunks=[
            dict(chunk_index=0, query_lens=q, prefix_lens=p, position_lens=pos)])
        c.setdefault("history_len", max(a + b for a, b in zip(pos, q)))
        count = sum(q)
    else:
        count = c["batch"] * c["q_len"]
    c["q_tokens"] = count
    if family == "glm":
        # The first page is a sentinel. The table records the physical
        # FlashMLA view, not the number of tokens visible to one request.
        pages, page = c["physical_kv_shape"][:2]
        c["pool_tokens"] = (pages - 1) * page
        c["shared_prefix_tokens"] = c["prefix_hit_tokens"]
    elif family == "hy4":
        c["shared_prefix_tokens"] = c["prefix_cache_tokens"]
    qshape = c["logical_shapes"][0]
    if (len(qshape) not in (3, 4) or qshape[-2:] != [c["q_heads"], c["head_dim"]]
            or qshape[0] * (qshape[1] if len(qshape) == 4 else 1) != count):
        raise WorkbookError(f"{c['shape_cell']}: inconsistent logical Q {qshape}, expected {count} rows")
    key = c["module"], c["phase"], c["input_len"]
    c["group"] = groups.setdefault(key, f"g{len(groups) + 1}")
    axis = f"q{count}" if prefill else f"b{c['batch']}"
    c["id"] = f"r{c['row']}_{c['phase']}_{c['group']}_i{c['input_len']}_{axis}"
    return c


def _deployment(rows, cases):
    """Expose parsed settings beside the text used to verify them."""
    first = cases[0]
    number, text = next((n, r["A"]) for n, r in rows.items() if r.get("A", "").startswith("部署"))
    version = re.search(r"SGLang\s+([\d.]+)", text, re.I)
    if not version:
        version = next((v for r in rows.values()
                        if (v := re.search(r"vLLM\s+([\w.+-]+)", r.get("A", ""), re.I))), None)
    return dict(source=f"A{number}", description=text, framework=version[0] if version else None,
                parallel=first["parallel"], model_precision=first["model_precision"],
                local_chunk_tokens=first["local_chunk_tokens"], page_size=first["page_size"],
                kv_dtype=first["kv_dtype"], speculative=first["speculative"],
                draft_tokens=first["draft_tokens"], accept_length=first.get("accept_length"),
                input_lengths=sorted({c["input_len"] for c in cases}), output_len=first["output_len"])


def plan_sizes(path, rank=0, chunk_tokens=None, names=None):
    try:
        tables = read_size_tables(path)
    except (OSError, BadZipFile, KeyError, ET.ParseError):
        # Let the existing reader diagnose malformed legacy containers.
        return None
    if not tables:
        return None
    plans = []
    for sheet, variant, family, rows in tables:
        groups, counts = {}, {}
        model = next(iter(next(iter(rows.values())).values())).strip()
        stages = {"prefill": [], "decode": []}
        try:
            for raw in _cases(family, rows, variant):
                c = _normalize(raw, family, variant, model, rank, groups)
                c["worksheet_op"] = rows[c["row"]].get("C", "")
                if names and not (names & {"attention", "mla", "sparse_attention",
                                           c["op_name"].casefold(), c["op_type"].casefold(),
                                           "".join(c["worksheet_op"].split()).casefold()}):
                    continue
                if chunk_tokens and chunk_tokens != c["local_chunk_tokens"]:
                    raise WorkbookError("explicit table shapes cannot be rechunked. Select --q-tokens instead")
                cid = c["id"]
                counts[cid] = counts.get(cid, 0) + 1
                if counts[cid] > 1:
                    c["id"] += f"_{counts[cid]}"
                stages[c["stage"]].append(c)
        except (KeyError, IndexError, ValueError) as exc:
            raise WorkbookError(f"{sheet}: {exc}") from exc
        for stage, cases in stages.items():
            if not cases:
                continue
            parallel = cases[0]["parallel"]
            world = max(parallel[k] for k in ("tp", "dp", "ep", "cp")) * parallel["pp"]
            if rank >= world:
                raise WorkbookError(f"{sheet}: rank {rank} outside world size {world}")
            plans.append(dict(format="sizes", variant=variant, sheet=sheet, stage=stage,
                              model=model, family=family, rank=rank, world_size=world, cases=cases,
                              deployment=_deployment(rows, cases),
                              output_len=cases[0]["output_len"], source_rows=rows,
                              original_backends=sorted({rows[c["row"]].get("C", "") for c in cases}),
                              notes=["Per-device reconstruction with synthetic state and dummy weights.",
                                     "The physical cache shape is distinct from the logical context."]))
    if not plans:
        raise WorkbookError("no matching native attention cases for the selected operators")
    return plans
