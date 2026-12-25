"""Map workbook rows to independent, rank-local module calls (no Torch needed)."""

import itertools
import re

from module_workbook import block_kind, has_rank, is_attention, read_scenarios
from module_sizes import plan_sizes
from read_workbook import WorkbookError


def _dtype(raw):
    key = raw.lower().removeprefix("torch.").replace("_", "")
    values = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "float16": "float16",
              "fp8": "fp8_e4m3", "fp8e4m3": "fp8_e4m3", "fp8e4m3fn": "fp8_e4m3",
              "fp8e4m3fnuz": "fp8_e4m3", "fp8e5m2": "fp8_e5m2"}
    if key not in values:
        raise WorkbookError(f"unmapped attention dtype: {raw}")
    return values[key]


def _phase(sheet, op):
    if sheet["stage"] == "prefill":
        return "prefill"
    stage = op["stage"].lower().replace("-", "_")
    if "draft" in stage or "nextn" in stage:
        if sheet.get("speculative") == "dspark" or op["module"].lower().startswith("dspark_body_"):
            return "dspark"
        return "draft_extend" if "extend" in stage else "draft_decode"
    return "target_verify" if "verify" in stage or sheet.get("speculative") else "decode"


def _hidden(ops):
    # Embedding IDs, flattened hyper-connections and EAGLE's concatenated
    # projection input do not have the module hidden width on their last axis.
    for op in ops:
        if op["op_name"].lower() in {"attn_norm_fused_add", "attn_norm", "vit_ln1", "mtp_pre_fc_norm_embedding"}:
            shapes = op["input_shapes"]
            if shapes and has_rank(shapes[0], 2):
                return shapes[0][-1]
    for op in reversed(ops):
        for shape in op.get("output_shapes", []):
            if has_rank(shape, 2) or has_rank(shape, 3):
                return shape[-1]
    if ops[0]["input_shapes"] and has_rank(ops[0]["input_shapes"][0], 2):
        return ops[0]["input_shapes"][0][-1]
    raise WorkbookError("missing hidden width and module input/output evidence")


def _dimensions(sheet, op, case):
    shapes = op["input_shapes"]
    dtypes = op["input_dtypes"]
    if len(shapes) != len(dtypes) or not shapes or not has_rank(shapes[0], 4):
        raise WorkbookError(f'{op["shape_cell"]}: expected logical Q [B,H,Q,D]')
    q = shapes[0]
    if len(shapes) == 4 and op["op_type"].lower() == "mla":
        _, q_rope, latent, k_rope = shapes
        if (not has_rank(q_rope, 4) or not has_rank(latent, 3) or not has_rank(k_rope, 3)
                or q[:3] != q_rope[:3] or latent[:2] != k_rope[:2] or latent[0] != q[0]
                or q[-1] != latent[-1] or q_rope[-1] != k_rope[-1]):
            raise WorkbookError(f'{op["shape_cell"]}: inconsistent split latent/RoPE layout')
        heads, width, v_dim, kv_len = 1, q[-1] + q_rope[-1], latent[-1], latent[1]
        layout = "absorbed_mla"
    elif len(shapes) == 3 and all(has_rank(s, 4) for s in shapes):
        _, k, v = shapes
        if k[:3] != v[:3] or k[0] != q[0] or k[-1] != q[-1] or q[1] % k[1]:
            raise WorkbookError(f'{op["shape_cell"]}: inconsistent Q/K/V layout')
        heads, width, v_dim, kv_len = k[1], q[-1], v[-1], k[2]
        layout = "qkv"
    else:
        raise WorkbookError(f'{op["shape_cell"]}: unknown layout. Expected Q/K/V or split absorbed MLA')
    if dtypes[-1] != dtypes[-2]:
        raise WorkbookError(f'{op["dtype_cell"]}: inconsistent K/V precision')
    dtype, kv_dtype = _dtype(dtypes[0]), _dtype(dtypes[-1])
    if case["family"] == "kimi" and case["phase"] == "prefill" and layout == "qkv":
        # Projected MHA rows contain an aggregated request dimension. SGLang's
        # absorbed path stores a latent and a rotary vector for each token.
        store = next((x for x in case["ops"] if x["op_name"] == "store_mla_kv"), None)
        if not store or len(store["input_shapes"]) < 2 or not all(has_rank(s, 2) for s in store["input_shapes"][:2]):
            raise WorkbookError("missing MLA latent and RoPE cache dimensions")
        latent, rope = store["input_shapes"][:2]
        heads, width, v_dim = 1, latent[-1] + rope[-1], latent[-1]
        kv_dtype = _dtype(sheet.get("kv_precision", dtypes[-1]))
        layout = "absorbed_mla"
        case["differences"].append(
            f'{op["shape_cell"]} aggregate MHA expands K/V over heads and {q[0]} requests. '
            f'Use a local Q slice and {width}-wide shared MLA cache from {store["shape_cell"]}.')
    case.update(layout=layout, batch=q[0], q_heads=q[1], q_len=q[2], head_dim=width,
                kv_heads=heads, v_dim=v_dim, kv_len=kv_len, kv_dtype=kv_dtype, dtype=dtype,
                logical_shapes=shapes, logical_dtypes=dtypes)
    if sheet["stage"] == "decode" and sheet.get("batch_size") and q[0] * sheet["dp"] != sheet["batch_size"]:
        case["differences"].append(
            f'{op["shape_cell"]} local batch {q[0]} × DP{sheet["dp"]} differs from '
            f'the declared queue {sheet["batch_size"]}. Preserve the local Q batch.')


def _chunk(index, queries, starts):
    # The DSA top-k and V4 window/compressed lengths describe visible keys.
    # Only the native backend can select those from the full request history.
    return dict(chunk_index=index, query_lens=queries, prefix_lens=starts, position_lens=starts)


def _pack(start, tokens, length):
    """Split a packed continuous chunk at request boundaries."""
    queries, starts = [], []
    while tokens:
        pos = start % length
        size = min(tokens, length - pos)
        queries.append(size)
        starts.append(pos)
        start += size
        tokens -= size
    return queries, starts


def _prefill_steps(sheet, op, case):
    q_len, batch, kv_len = case["q_len"], case["batch"], case["kv_len"]
    kind = block_kind(op)
    tail = kind == "prefill_remainder_tokens"
    budget = sheet.get("local_chunk_tokens")
    local = sheet.get("local_remainder_tokens") if tail else budget
    slice_id = re.search(r"_slice(\d+)$", op["op_name"], re.I)
    if slice_id:
        # A named slice is one observation at an explicit KV depth. Don't
        # combine it with the other rows or divide the per-rank Q axis again.
        # Kimi marks its short final slice as Prefill_Chunk. Compare the
        # observed Q axes before applying any user override to full chunks.
        if kv_len == sheet["input_len"] and int(slice_id[1]) > 0:
            previous = op["op_name"][:slice_id.start(1)] + str(int(slice_id[1]) - 1)
            q = op["input_shapes"][0]
            for other in case["ops"]:
                if other["op_name"] == previous and other["input_shapes"]:
                    prior = other["input_shapes"][0]
                    if (has_rank(prior, 4) and prior[:2] == q[:2] and prior[3] == q[3]
                            and prior[2] > q_len):
                        case["short_final_slice"] = True
        size = budget if sheet.get("chunk_source") == "override" and not (
            tail or case.get("short_final_slice")) else q_len
        if size > kv_len:
            raise WorkbookError(f"slice query length {size} exceeds KV depth {kv_len}")
        if local and size != local:
            case["differences"].append(
                f"Module entry uses the {size}-token attention slice instead of the "
                f"{local}-token module budget.")
        return [_chunk(int(slice_id[1]), [size], [kv_len - size])]
    if case["family"] == "vision" or not kind or not local:
        return [_chunk(0, [q_len] * batch, [max(0, kv_len - q_len)] * batch)]
    if local != q_len * batch:
        case["differences"].append(
            f'{op["shape_cell"]} Q describes {batch} × {q_len}. Pack {local} tokens '
            f'using the module token axis and actual request length {sheet["input_len"]}.')
    cp = sheet["cp"]
    cp_rank = (case["rank"] // sheet["attention_tp"]) % cp
    blocks = sheet.get("full_chunks")
    if blocks is None:
        # If the queue size is ambiguous, one representative forward can
        # still be run without inventing an entire history.
        if tail:
            offset = max(0, sheet["input_len"] - local * cp)
        else:
            offset = 0
        indices = [0]
    else:
        offset = 0
        indices = [blocks] if tail else range(blocks)
    if len(indices) > 100000 or 1 + (local - 1) // sheet["input_len"] > 100000:
        raise WorkbookError("packed request schedule exceeds 100000 steps or active requests")
    stages = []
    for index in indices:
        start = offset + index * budget * cp + cp_rank * local
        queries, positions = _pack(start, local, sheet["input_len"])
        stages.append(_chunk(index, queries, positions))
    if not stages:
        raise WorkbookError("no full chunks for this queue and prefill budget")
    return stages


def _assign_phase(sheet, case, op, derived):
    phase = case["phase"]
    n = case["draft_tokens"]
    changes = case["differences"]
    if phase == "prefill":
        steps = _prefill_steps(sheet, op, case)
        case["chunks"] = steps
        for key in ("query_lens", "prefix_lens", "position_lens"):
            case[key] = steps[0][key]
        case.update(batch=len(case["query_lens"]), q_len=max(case["query_lens"]))
        if sheet["cp"] > 1:
            changes.append("CP communication simulated with rank-local Q and visible KV. "
                           "The original rank's page numbers and scatter order are unknown.")
    elif phase == "draft_decode":
        changes.append("Align the first substep to this row's KV length. Later substeps "
                       "append one token each. Other stages have their own KV anchors.")
        if n < 2:
            raise WorkbookError("no draft decode forward for fewer than two fixed EAGLE steps")
        case["substeps"] = n - 1
    elif phase == "draft_extend" and derived:
        # EagleDraftWorker reuses its model after verification.
        # The full draft window is extended; acceptance only selects rows.
        case["q_len"] = sheet["verify_tokens"]
        case["logical_shapes"] = [list(x) for x in op["input_shapes"]]
        case["logical_shapes"][0][2] = case["q_len"]
        if len(case["logical_shapes"]) == 4:
            case["logical_shapes"][1][2] = case["q_len"]
        case["inferred_from"] = "DAS eagle_worker_v2._draft_extend_for_decode / eagle_worker_common.prepare_for_draft_extend"
        changes.append("Draft extend inferred from the fixed EAGLE V2 window. "
                       "The original draft row records decode only.")
        if not n:
            changes.append("Zero-step extension assumes SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND is off.")
    elif phase in {"target_verify", "dspark"} and n:
        expected = n if phase == "dspark" else n + 1
        if expected != case["q_len"]:
            raise WorkbookError(f"{phase} requires {expected} query positions per request")
    if case["family"] == "kimi" and phase.startswith("draft_"):
        for row in sheet["operators"]:
            if row["stage"] == op["stage"] and row["op_name"] == "eagle3_down_proj":
                shapes = row["input_shapes"]
                if len(shapes) > 1 and has_rank(shapes[1], 2):
                    case.update(eagle_intermediate_size=shapes[1][0], eagle_mlp_cell=row["shape_cell"])
                break
    if sheet["ep"] > 1 and any(o["op_name"] == "fused_moe_gate" for o in case["ops"]):
        changes.append(f'Single-device execution requires native EP1 support. EP{sheet["ep"]} '
                       'expert distribution and communication are outside this run.')


def _is_supported_mtp(sheet):
    return (sheet.get("speculative") in {"mtp", "eagle", "eagle3"}
            and sheet.get("draft_topk") == 1 and sheet.get("draft_tokens", -1) >= 0
            and sheet.get("verify_tokens") == sheet["draft_tokens"] + 1)


def _sparse_history(sheet, case):
    """Anchor decode to the indexer's input, before top-k selection."""
    if case["family"] not in ("glm", "v4") or case["stage"] != "decode":
        return
    factor = 4 if case["family"] == "v4" else 1
    # V4's CSA indexer addresses one compressed key per four tokens.
    # SWA/HCA and DSpark share the same observation only when depths agree.
    def depths(ops):
        return [(row["shape_cell"], row["input_shapes"][0][-1] * factor)
                for row in ops if row["op_name"] == "indexer_topk"
                and row["input_shapes"] and has_rank(row["input_shapes"][0], 2)]
    observed = depths(case["ops"]) or depths(sheet["operators"])
    if not observed:
        case["differences"].append("No sparse indexer depth. Start at the prompt length.")
        return
    if len({n for _, n in observed}) != 1:
        raise WorkbookError(f"ambiguous sparse indexer history: {observed}")
    cell, length = observed[0]
    if length < case["q_len"]:
        raise WorkbookError(f"{cell}: sparse indexer history shorter than the query")
    case.update(history_len=length, history_source=cell)
    case["differences"].append(
        f"Full depth including the first query is {length}, inferred from {cell} × {factor}. "
        "The sparse attention K axis describes selected keys only.")


def _make_case(sheet, rank, ops, targets, previous, op, derived=False):
    stage, module = op["stage"], op["module"]
    primary = op if op in targets else targets[0]
    phase = "draft_extend" if derived else _phase(sheet, op)
    family = "vision" if op["op_name"] == "vit_bi_attention" else sheet["family"]
    changes = []
    pp = re.search(r"pp_stage(\d+)", stage, re.I)
    pp_index = int(pp[1]) if pp else rank // sheet["tp"]
    source_rank = pp_index * sheet["tp"] + rank % sheet["tp"]
    if source_rank != rank:
        changes.append(f"PP stage {pp_index} belongs to original rank {source_rank}. "
                       f"Keep TP coordinate {rank % sheet['tp']} from requested rank {rank}.")
    case = dict(
        id=f"r{primary['row']}_{phase}", module=module, phase=phase, family=family,
        model=sheet["model"], rank=source_rank, pp_stage=pp_index,
        row=primary["row"], stage=sheet["stage"], source_stage=stage,
        attention_row=op["row"] if is_attention(op) else None,
        shape_cell=primary["shape_cell"], dtype_cell=primary["dtype_cell"],
        op_type=primary["op_type"], op_name=primary["op_name"], derived=derived,
        ops=ops, previous_op=previous, targets=[o["row"] for o in targets],
        input_len=sheet["input_len"], output_len=sheet["output_len"],
        page_size=sheet.get("page_size"), page_size_source=sheet["page_size_source"], differences=changes,
        substeps=1, draft_tokens=sheet.get("draft_tokens", 0),
        draft_topk=sheet.get("draft_topk"),
        accept_probability=sheet.get("accept_probability"), speculative=sheet.get("speculative"),
        layer_count=primary.get("layer_count"), local_chunk_tokens=sheet.get("local_chunk_tokens"),
        model_precision=sheet.get("model_precision"), mem_fraction_static=sheet.get("mem_fraction_static"),
    )
    case["parallel"] = {k: sheet[k] for k in ("tp", "dp", "pp", "cp", "ep", "attention_tp")}
    try:
        if not is_attention(op):
            raise WorkbookError("no supported attention boundary for the selected module")
        _dimensions(sheet, op, case)
        case["hidden_size"] = _hidden(ops)
        if family == "unknown":
            raise WorkbookError(f"no verified module adapter for {sheet['model']}")
        if phase in {"draft_decode", "draft_extend"} and not _is_supported_mtp(sheet):
            raise WorkbookError("unverified draft worker or missing top-k 1 MTP parameters")
        _assign_phase(sheet, case, op, derived)
        _sparse_history(sheet, case)
    except WorkbookError as exc:
        case["unsupported_reason"] = str(exc)
    return case


def _selected(op, names):
    return (is_attention(op) if names is None else
            bool({op["op_name"].lower(), op["op_type"].lower()} & names)
            or "attention" in names and is_attention(op))


def _schedule(sheet, rank, names):
    previous, groups = None, {}
    for _, iterator in itertools.groupby(sheet["operators"], key=lambda op: (op["stage"], op["module"])):
        ops = list(iterator)
        targets = [op for op in ops if _selected(op, names)]
        attention = [op for op in ops if is_attention(op)]
        if targets:
            # Several source slices share projections, but each records a
            # different attention context. Keep each addressable by --row
            # even when it isn't part of the default profile selection.
            # A separate MoE/projection target outside the slices belongs to
            # the enclosing module once, not to every alternative KV length.
            anchors = [t for t in targets if is_attention(t)] or (attention or targets)[:1]
            for index, op in enumerate(anchors):
                selected = [t for t in targets if t is op or (index == 0 and not is_attention(t))]
                case = _make_case(sheet, rank, ops, selected, previous, op)
                key = (case["module"], case["pp_stage"], case["family"], case["rank"],
                       "draft" if case["phase"].startswith("draft_") else case["phase"],
                       *(case.get(k) for k in ("hidden_size", "q_heads", "kv_heads", "head_dim",
                                             "v_dim", "kv_dtype", "dtype", "page_size")))
                case["group"] = groups.setdefault(key, f"g{len(groups) + 1}")
                yield case
                if (case["phase"] == "draft_decode" and is_attention(op) and _is_supported_mtp(sheet)
                        and sheet["family"] in {"glm", "kimi", "qwen", "hy3"}
                        and not any(_phase(sheet, row) == "draft_extend" and row["module"] == case["module"]
                                    for row in sheet["operators"])):
                    extra = _make_case(sheet, rank, ops, selected, previous, op, derived=True)
                    extra["group"] = case["group"]
                    yield extra
        previous = ops[-1]


def plan_workbook(path, rank=0, chunk_tokens=None, op_types=None):
    """Build one JSON-serializable plan per sheet. Workbook text is never code."""
    if type(rank) is not int or rank < 0:
        raise WorkbookError("rank must be a nonnegative integer")
    if chunk_tokens is not None and (type(chunk_tokens) is not int or chunk_tokens <= 0):
        raise WorkbookError("--prefill-chunk-tokens must be a positive integer")
    if isinstance(op_types, str):
        op_types = [op_types]
    names = None if not op_types else {s.casefold() for s in op_types}
    # Probe independently of the public operator-table reader. It is also
    # used by standalone-triton-op and must keep its legacy return format.
    sizes = plan_sizes(path, rank, chunk_tokens, names)
    if sizes is not None:
        return sizes
    configs = read_scenarios(path, chunk_tokens)
    for sheet in configs:
        if rank >= sheet["world_size"]:
            raise WorkbookError(f"{sheet['sheet']}: rank {rank} outside world size {sheet['world_size']}")
        sheet["rank"] = rank
        sheet["cases"] = list(_schedule(sheet, rank, names))
    return configs
