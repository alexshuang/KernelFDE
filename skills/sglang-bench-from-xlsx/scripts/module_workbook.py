"""Decode model metadata and rank-local token budgets without loading a model."""

import re
from pathlib import Path

from read_workbook import WorkbookError, _parse_labels, _parse_shapes, read_workbook

SEP = r"\s*(?:[:：=]\s*)?"
TOKEN_COUNT = r"(\d+[kK]?)(?![\w.])"
NUMBER = r"(\d+(?:\.\d+)?|\.\d+)(?![\d.])"
BOOLEAN = r"(true|false|yes|no|on|off|0|1)\b"
PRECISION = r"(mxfp[48]|fp8(?:[_ -]?e[45]m[23](?:fnuz|fn)?)?|bf16|bfloat16|fp16|float16|fp32|float32|auto)\b"
INTEGER_FIELDS = {
    "input_len",
    "text_input_len",
    "output_len",
    "batch_size",
    "tp",
    "chunk_size",
    "prefill_full_tokens",
    "prefill_remainder_tokens",
    "gpus_per_node",
    "page_size",
    "physical_page_size",
    "profile_start_step",
    "prefix_cache",
}
BOOLEAN_FIELDS = {"pd_split", "dp_attention", "speculation"}
FIELD_PATTERNS = {
    "input_len": rf"(?:输入(?:长度)?|\binput[_ -]?len(?:gth)?\b){SEP}{TOKEN_COUNT}",
    "output_len": rf"(?:输出(?:长度)?|\boutput[_ -]?len(?:gth)?\b){SEP}{TOKEN_COUNT}",
    "batch_size": rf"(?:批大小|\bbatch(?:[_ -]?size)?\b|\bbs){SEP}{TOKEN_COUNT}",
    "tp": rf"\btp(?:[_ -]?size)?{SEP}{TOKEN_COUNT}",
    "chunk_size": rf"\b(?:chunked[_ -]?prefill[_ -]?size|prefill[_ -]?chunk[_ -]?tokens|chunk(?:[_ -]?size)?){SEP}{TOKEN_COUNT}",
    "gpus_per_node": rf"\bgpus[_ -]?per[_ -]?node\b{SEP}{TOKEN_COUNT}",
    "page_size": rf"(?:页大小|\bpage[_ -]?size\b){SEP}{TOKEN_COUNT}",
    "profile_start_step": rf"\bprofile[_ -]?start[_ -]?step\b{SEP}{TOKEN_COUNT}",
    "prefix_cache": rf"\bprefix[_ -]?cache\b{SEP}{TOKEN_COUNT}",
    "mem_fraction_static": rf"\b(?:memory[_ -]?ratio|mem[_ -]?fraction[_ -]?static)\b{SEP}{NUMBER}",
    "tpot_ms": rf"\btpot(?:\s+sla)?\s*(?:(?:<=|≤|<|:|=)\s*)?{NUMBER}\s*ms\b",
    "framework": rf"(?:框架|\bframework\b){SEP}([\w.-]+)",
    "model_path": rf"""(?:模型路径|\bmodel[_ -]?path\b){SEP}("[^"]+"|'[^']+'|[^\s，,;；]+)""",
    "backend": rf"(?:注意力后端|\battention[_ -]?backend\b|\bbackend\b){SEP}([\w-]+)",
    "model_dtype": rf"\b(?:model|compute)[_ -]?dtype\b{SEP}{PRECISION}",
    "kv_precision": rf"\b(?:kv(?:[_ -]?cache)?[_ -]?dtype|kv(?:[_ -]?cache)?(?:精度)?)\b{SEP}{PRECISION}",
    "attention_precision": rf"(?:attention[_ -]?dtype|attention\s*精度){SEP}{PRECISION}",
    "pd_split": rf"\b(?:pd[_ -]?split|pd[_ -]?disaggregation)\b{SEP}{BOOLEAN}",
    "dp_attention": rf"\b(?:enable[_ -]?dp[_ -]?attention|dpa)\b{SEP}{BOOLEAN}",
    "speculation": rf"\b(?:speculation|speculative[_ -]?decoding)\b{SEP}{BOOLEAN}",
}
TABLE_LABELS = {
    "模型名称": "model",
    "模型": "model",
    "model": "model",
    "model name": "model",
    "数据精度": "model_precision",
    "模型精度": "model_precision",
    "precision": "model_precision",
    "model precision": "model_precision",
    "model path": "model_path",
    "模型路径": "model_path",
    "batch size": "batch_size",
    "bs": "batch_size",
    "输入长度": "input_len",
    "input len": "input_len",
    "输出长度": "output_len",
    "output len": "output_len",
    "tp": "tp",
    "chunk size": "chunk_size",
    "chunked prefill size": "chunk_size",
    "prefill chunk tokens": "chunk_size",
    "page size": "page_size",
    "页大小": "page_size",
    "attention backend": "backend",
    "显存比例": "mem_fraction_static",
    "mem fraction static": "mem_fraction_static",
    "kv cache dtype": "kv_precision",
    "model dtype": "model_dtype",
}
ATTENTION_TYPES = {"mha", "gqa", "mqa", "mla", "sparse_attn", "attention", "full_attention"}
TOKEN_ID_DTYPES = {"i32", "i64", "int32", "int64", "long"}
SAME_CALL = re.compile(r"同一次调用|这一次调用|same (?:run|call)", re.I)
IDENTITY = ("model", "model_path", "input_len", "output_len", "scenario_label")
SHARED = (*IDENTITY, "model_precision", "kv_precision", "model_dtype", "attention_precision",
          "framework", "mem_fraction_static", "prefix_cache", "gpus_per_node", "backend")
FAMILIES = {
    "v4": ("deepseekv4",), "glm": ("glm5",), "kimi": ("kimi26", "kimik26"),
    "hy3": ("hy3", "hunyuanv3"), "qwen": ("qwen35", "qwen3vl"),
}


def token_count(value):
    text = str(value).strip().lower()
    return int(text[:-1]) * 1024 if text.endswith("k") else int(text)


def normalize(field, value):
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if field in INTEGER_FIELDS:
        return token_count(text)
    if field in BOOLEAN_FIELDS:
        return text.lower() in {"true", "yes", "on", "1"}
    if field in {"mem_fraction_static", "tpot_ms"}:
        return float(text)
    if field in {"model_precision", "kv_precision", "attention_precision", "model_dtype"}:
        precision = re.sub(r"[_ -]+", "", text).lower().removeprefix("torch.")
        return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(precision, precision)
    if field in {"framework", "scenario_label", "backend"}:
        return text.lower()
    if field == "model_path" and len(text) >= 2 and text[0] in {"'", '"'} and text[-1] == text[0]:
        return text[1:-1]
    return text


def has_rank(shape, rank):
    return isinstance(shape, list) and len(shape) == rank and all(dim > 0 for dim in shape)


def physical_page_size(operator):
    # FlashAttention's named block_table identifies the concrete cache layout
    # [num_blocks, page_block_size, num_heads_k, head_size]. A logical K/V
    # sequence dimension alone cannot establish page size.
    if operator["op_name"].casefold() != "flash_attn_with_kvcache":
        return None
    operands = dict(zip(
        (name.casefold() for name in operator.get("input_names", [])),
        operator["input_shapes"],
    ))
    k_cache, v_cache = operands.get("k_cache"), operands.get("v_cache")
    if has_rank(k_cache, 4) and k_cache == v_cache and has_rank(operands.get("block_table"), 2):
        return k_cache[1]
    return None


def collect_facts(sheet):
    facts = {}

    def add(field, value, cell, origin=None):
        if value is None or not str(value).strip():
            return
        try:
            value = normalize(field, value)
        except ValueError:
            return
        entry = {"value": value, "sheet": sheet["name"], "cell": cell}
        if origin:
            entry["origin"] = origin
        facts.setdefault(field, []).append(entry)

    metadata = sheet["metadata"]
    for cell, value in metadata.items():
        text = str(value).strip()
        label = re.sub(r"[_-]", " ", text.rstrip(":：")).casefold()
        field = TABLE_LABELS.get(label)
        coord = re.fullmatch(r"([A-Z]+)(\d+)", cell)
        if field and coord:
            neighbor = f"{coord[1]}{int(coord[2]) + 1}"
            add(field, metadata.get(neighbor), neighbor)
        for field, pattern in FIELD_PATTERNS.items():
            for match in re.finditer(pattern, text, re.I):
                key = "text_input_len" if field == "input_len" and "image_size" in text else field
                add(key, match[1], cell)
        for match in re.finditer(r"(?:^|/)\s*(s\d+)\s*(?=[/（(]|$)", text, re.I):
            add("scenario_label", match[1], cell)
        # Scenario rows select a specific release out of a list of models in A2.
        if match := re.match(r"([^/]+?)\s+(fp4|fp8|mxfp4|w4a16|bf16)\b", text, re.I):
            if re.search(r"框架|\bframework\b", text, re.I):
                add("scenario_model", match[1], cell)
                add("scenario_precision", match[2].lower(), cell)
        if match := re.search(r"\bseqlen\s+(\d+k?)\s*/\s*(\d+k?)\b", text, re.I):
            add("input_len", match[1], cell)
            add("output_len", match[2], cell)
        if match := re.search(rf"attention\s*(?:和|与|及|and|/)\s*KV\s*(?:都是|均为|both)?{SEP}{PRECISION}", text, re.I):
            add("attention_precision", match[1], cell)
            add("kv_precision", match[1], cell)
        for key, pattern in (
            ("pd_split", r"(不分|不做|启用|采用|分离|分开|分)\s*PD\b"),
            ("dp_attention", r"(不开启?|关闭|禁用|开启?|启用)\s*DPA\b"),
            ("speculation", r"(不开启?|关闭|禁用|开启?|启用)\s*投机"),
        ):
            if match := re.search(pattern, text, re.I):
                add(key, not match[1].startswith(("不", "关闭", "禁用")), cell)
        if re.search(r"(?:一|1)\s*张?卡\s*(?:一|1)\s*(?:个)?实例", text):
            add("tp", 1, cell)
        if re.search(r"\bDPA\s*两侧都开", text, re.I):
            add("dp_attention", True, cell)
        if match := re.search(r"\btpot\s*(\d+(?:\.\d+)?)\s*ms内", text, re.I):
            add("tpot_ms", match[1], cell)
        for match in re.finditer(r"\b(cp|ep|pp|dp)(?:[_ -]?size)?\s*[:：=]?\s*(\d+)\b", text, re.I):
            add(match[1].lower(), int(match[2]), cell)
        for match in re.finditer(r"(\d+)\s*张?卡", text):
            add("world_size", int(match[1]), cell)
        if match := re.search(r"(?:投机解码|speculative[_ -]?algorithm)\s*[:：=]?\s*(dspark|mtp|eagle3?)\b", text, re.I):
            add("speculative", match[1].lower(), cell)
        if match := re.search(r"""\bmtp_param\s*=\s*["']?(\d+)["']?""", text, re.I):
            add("mtp_param", match[1], cell)
            if len(match[1]) == 3:
                add("draft_tokens", int(match[1][0]), cell)
                add("draft_topk", int(match[1][1]), cell)
                add("verify_tokens", int(match[1][2]), cell)
        if match := re.search(r"\bD\s*=\s*(\d+)\b", text, re.I):
            add("draft_tokens", int(match[1]), cell)
        if match := re.search(r"\bmtp_acceptance_rate\s*=\s*(\d*\.?\d+)", text, re.I):
            add("accept_probability", float(match[1]), cell)
        if match := re.search(r"每步期望产出\s*(\d+(?:\.\d+)?)", text):
            add("reported_accept_length", float(match[1]), cell)
    for op in sheet["operators"]:
        _outputs(op)
        stage = block_kind(op)
        if stage:
            add(stage, token_axis(op), op["shape_cell"], "shape")
        if op["op_name"].casefold() == "lm_head_prefill" and op["input_shapes"]:
            if has_rank(op["input_shapes"][0], 2):
                add("lm_head_rows", op["input_shapes"][0][0], op["shape_cell"])
        add("physical_page_size", physical_page_size(op), op["shape_cell"], "physical_layout")
    return facts


def _outputs(op):
    for col, item in op.get("details", {}).items():
        key = re.sub(r"\s+", "_", item["header"].strip().casefold())
        raw = item["value"]
        cell = f"{col}{op['row']}"
        try:
            if key in ("output_shape", "output_shapes"):
                op.update(output_shapes=_parse_shapes(raw), output_shape_cell=cell)
            elif key in ("output_dtype", "output_dtypes"):
                op.update(output_dtypes=_parse_labels(raw, key), output_dtype_cell=cell)
            elif key == "layer_count" and raw.isdigit():
                op.update(layer_count=int(raw), layer_count_cell=cell)
        except ValueError as exc:
            op.setdefault("errors", []).append(f"{cell}: {exc}")


def is_attention(op):
    return (op["op_type"].casefold() in ATTENTION_TYPES or
            bool(re.fullmatch(r"(?:gqa|mqa|mha|mla)(?:_paged)?_(?:attention|attn)(?:_slice\d+)?",
                              op["op_name"], re.I)))


def token_axis(op):
    """Count one rank's tokens only where the axis has an established meaning."""
    shapes, dtypes = op["input_shapes"], op["input_dtypes"]
    if not shapes or len(shapes) != len(dtypes):
        return None
    name = op["op_name"].casefold()
    first = shapes[0]
    if name in {"embedding_prefill", "embedding"}:
        ids = next((i for i, n in enumerate(op.get("input_names", []))
                    if n.casefold() in {"input_ids", "token_ids", "indices"}), 0)
        if ids < len(shapes) and has_rank(shapes[ids], 1) and dtypes[ids].casefold().removeprefix("torch.") in TOKEN_ID_DTYPES:
            return shapes[ids][0]
    if name in {"attn_norm_fused_add", "attn_norm", "final_norm", "ffn_norm"}:
        if has_rank(first, 2) and [first[1]] in shapes[1:]:
            return first[0]
    if name == "qkv_proj" and len(shapes) >= 2 and has_rank(first, 2) and has_rank(shapes[1], 2):
        if first[1] in shapes[1]:
            return first[0]
    # Ignore batch-padded or aggregate vision/MLA views and per-head flattened norms.
    if is_attention(op) and len(shapes) >= 3 and has_rank(first, 4) and first[0] == 1:
        return first[2]
    return None


def block_kind(op):
    stage = re.sub(r"[\s-]+", "_", op["stage"].casefold())
    if stage.startswith(("prefill_remainder", "prefill_remainer")):
        return "prefill_remainder_tokens"
    if stage.startswith(("prefill_chunk", "prefill_pp_stage")):
        return "prefill_full_tokens"
    return None


def _where(items):
    return ", ".join(f"{x['sheet']}!{x['cell']}={x['value']}" for x in items)


def _unique(key, items):
    values = {x["value"] for x in items}
    if len(values) > 1:
        raise WorkbookError(f"conflicting {key}: {_where(items)}")
    return next(iter(values), None)


def _local_axis(items, cp, declared):
    sizes = {x["value"] for x in items}
    if not sizes:
        return None
    if len(sizes) > 1:
        if len(sizes) == 2 and min(sizes) * cp == max(sizes):
            return min(sizes)
        raise WorkbookError(f"conflicting prefill token axes: {_where(items)}. Specify --prefill-chunk-tokens")
    size = sizes.pop()
    if cp > 1 and size == declared:
        return size // cp
    return size


def _prefill(cfg, override):
    ev, notes, cp = cfg["evidence"], cfg["notes"], cfg["cp"]
    declared = cfg.get("chunk_size")
    full = ev.get("prefill_full_tokens", [])
    tail = ev.get("prefill_remainder_tokens", [])
    if override is not None:
        local, source = override, "override"
    elif full:
        local, source = _local_axis(full, cp, declared), "shape"
    elif declared and declared % cp == 0:
        local, source = declared // cp, "metadata"
    else:
        local, source = None, None
    if not local:
        if full or declared or override is not None:
            raise WorkbookError("expected positive rank-local token count and complete CP group")
        notes.append("Missing local prefill budget. Use target Q rows individually.")
        return
    if (declared and local * cp != declared) or any(e["value"] not in {local, local * cp} for e in full):
        notes.append(f"Using local budget {local} from {source}. Other evidence: "
                     f"{_where(full + ev.get('chunk_size', []))}.")
    queued = cfg.get("batch_size")
    inferred = _unique("lm_head_rows", ev.get("lm_head_rows", []))
    if queued and queued % cfg["dp"]:
        notes.append("DP request distribution is unknown. Simulate the observed chunk shapes.")
        count = None
    else:
        count = queued // cfg["dp"] if queued else inferred
    remainder = count * cfg["input_len"] % (local * cp) if count else None
    tail_local = _local_axis(tail, cp, remainder)
    if count and tail_local is not None and tail_local * cp != remainder:
        notes.append(f"Observed tail {_where(tail)} differs from computed group tail {remainder}.")
        if not queued:
            count = None
    if count and not queued:
        if tail_local is not None or remainder == 0:
            cfg.update(batch_size=count * cfg["dp"], batch_source="lm_head_prefill")
        else:
            count = None
    cfg.update(chunk_size=local * cp, local_chunk_tokens=local, local_remainder_tokens=tail_local,
               chunk_source=source, requests_per_group=count,
               full_chunks=count * cfg["input_len"] // (local * cp) if count else None)


def _stage(sheet):
    phases = {p for op in sheet["operators"] for p in ("prefill", "decode")
              if op["stage"].casefold().startswith(p)}
    if not phases:
        name = sheet["name"].casefold()
        phases = {p for p, alias in (("decode", "解码"), ("prefill", "预填充")) if p in name or alias in name}
    if len(phases) != 1:
        raise WorkbookError("expected one prefill or decode stage")
    return phases.pop()


def _same_run(left, right):
    for key in IDENTITY:
        if left.get(key) and right.get(key):
            if {str(x["value"]).casefold() for x in left[key]}.isdisjoint(
                    str(x["value"]).casefold() for x in right[key]):
                return False
    return True


def _config(path, sheet, ev, chunk_tokens):
    cfg = {key: _unique(key, items) for key, items in ev.items()
           if key not in {"prefill_full_tokens", "prefill_remainder_tokens", "lm_head_rows", "backend"}}
    stage = _stage(sheet)
    name = cfg.get("scenario_model", cfg.get("model", path.stem))
    ident = re.sub("[^a-z0-9]", "", name.casefold())
    family = next((k for k, prefixes in FAMILIES.items() if ident.startswith(prefixes)), "unknown")
    notes = list(sheet["errors"])
    cfg.update(model=name, family=family, model_precision=cfg.get("scenario_precision", cfg.get("model_precision")),
               stage=stage, sheet=sheet["name"], workbook=path.name, metadata=sheet["metadata"],
               evidence=ev, notes=notes, operators=sheet["operators"],
               original_backends=sorted({x["value"] for x in ev.get("backend", [])}),
               page_size=cfg.get("page_size", cfg.get("physical_page_size")),
               batch_source="metadata" if cfg.get("batch_size") else None)
    for key in ("tp", "dp", "ep", "pp", "cp"):
        cfg.setdefault(key, 1)
    if min(cfg[k] for k in ("tp", "dp", "ep", "pp", "cp")) < 1:
        raise WorkbookError("parallel dimensions must be positive")
    cfg.setdefault("world_size", cfg["tp"] * cfg["pp"])
    if cfg["world_size"] != cfg["tp"] * cfg["pp"] or cfg["tp"] % (cfg["dp"] * cfg["cp"]) or cfg["tp"] % cfg["ep"]:
        raise WorkbookError("inconsistent TP / PP / DP / EP / CP topology")
    cfg["attention_tp"] = cfg["tp"] // (cfg["dp"] * cfg["cp"])
    cfg["page_size_source"] = ("metadata" if "page_size" in ev else
                               "physical_layout" if "physical_page_size" in ev else "runtime")
    if "page_size" in ev and "physical_page_size" in ev and cfg["physical_page_size"] != cfg["page_size"]:
        notes.append(f'Page size {_where(ev["page_size"])} differs from {_where(ev["physical_page_size"])}.')
    if any(key in cfg and cfg[key] is not None and cfg[key] < 1 for key in ("page_size", "batch_size")):
        raise WorkbookError("page size and batch size must be positive")
    for key in ("input_len", "output_len"):
        if cfg.get(key, 0) < 1:
            raise WorkbookError(f"missing or invalid {key}")
    if not 0 <= cfg.get("accept_probability", 1) <= 1:
        raise WorkbookError("mtp_acceptance_rate must be within [0, 1]")
    if cfg.get("mtp_param"):
        cfg.setdefault("speculative", "mtp")
    if cfg.get("speculative") and cfg.get("speculation") is False:
        raise WorkbookError("conflicting speculation settings")
    if cfg.get("draft_tokens") and "accept_probability" in cfg:
        p = cfg["accept_probability"]
        cfg["accept_length"] = sum(p ** i for i in range(cfg["draft_tokens"] + 1))
        if abs(cfg.get("reported_accept_length", cfg["accept_length"]) - cfg["accept_length"]) > .00051:
            notes.append("Reported expected accepted length differs from draft count and probability.")
    if stage == "prefill":
        _prefill(cfg, chunk_tokens)
    return cfg


def read_scenarios(path, chunk_tokens=None):
    """Keep original table evidence separate from values shared between tabs."""
    path = Path(path)
    sheets = read_workbook(path, include_details=True)
    facts = [collect_facts(s) for s in sheets]
    configs = []
    for sheet, own in zip(sheets, facts):
        peers = [peer for peer in facts if peer is not own and _same_run(peer, own)]
        same = any(SAME_CALL.search(t) for t in sheet["metadata"].values())
        ev = dict(own)
        if "batch_size" not in own and "lm_head_rows" not in own and _stage(sheet) == "prefill":
            # A decode tab can explicitly link back to a sparse prefill tab.
            linked = [item for tab, peer in zip(sheets, facts)
                      if peer in peers and any(SAME_CALL.search(t) for t in tab["metadata"].values())
                      for item in peer.get("batch_size", [])]
            if linked:
                ev["batch_size"] = linked
        for key in (*SHARED, *(("page_size", "physical_page_size", "tp", "batch_size") if same else ())):
            if key not in ev:
                items = [item for peer in peers for item in peer.get(key, [])]
                if items:
                    ev[key] = items
        try:
            configs.append(_config(path, sheet, ev, chunk_tokens))
        except ValueError as exc:
            raise WorkbookError(f'{path.name}/{sheet["name"]}: {exc}') from exc

    for decode in configs:
        if decode["stage"] != "decode":
            continue
        matches = [s for s in configs if s["stage"] == "prefill" and s["cp"] == 1
                   and _same_run(s["evidence"], decode["evidence"])]
        if len(matches) == 1:
            prefill = matches[0]
            if prefill.get("local_chunk_tokens"):
                decode.update(local_chunk_tokens=prefill["local_chunk_tokens"],
                              local_remainder_tokens=prefill["local_remainder_tokens"],
                              chunk_source=prefill["sheet"])
                if any(SAME_CALL.search(t) for t in decode["metadata"].values()):
                    decode["chunk_size"] = prefill["chunk_size"]
    return configs
