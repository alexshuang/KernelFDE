"""DeepSeek V4.1 Attention size tables. All dimensions here are rank-local."""

import re

from module_workbook import WorkbookError


def _find(rows, column, pattern):
    hits = [(i, r) for i, r in rows.items() if re.search(pattern, r.get(column, ""))]
    if len(hits) != 1:
        raise WorkbookError(f"V4.1 expected one {column} /{pattern}/, found {[i for i, _ in hits]}")
    return hits[0]


def _n(text, pattern):
    match = re.search(pattern, text)
    if not match:
        raise WorkbookError(f"V4.1 expected /{pattern}/ in {text!r}")
    return int(match[1])


def _network(rows, draft, ep):
    """Read N,K,G rather than the packed weight shapes (which vary with quantization)."""
    layers = {r["B"]: i for i, r in rows.items() if "B" in r and "E" in r}
    evidence = set()

    def dim(name, col="E"):
        evidence.add(layers[name])
        return int(rows[layers[name]][col])

    h = dim("attn.wo_b")
    groups, rank = dim("attn.wo_a", "G"), dim("attn.wo_a")
    query = dim("attn.wq_b", "F")
    gate = "draft.mlp.gate" if draft else "mlp.gate"
    experts = dim(gate)
    moe_row, moe = _find(rows, "B", ("草稿" if draft else "主模型") + r"\s*W13\b")
    k = _n(moe["C"], r"选\s*(\d+)")
    width = dim("shared.down_proj", "F")
    hc = dim("mHC · 混合系数", "F") // h
    idx_heads = dim("indexer.weights_proj")
    idx_row, idx = _find(rows, "B", r"^C2\s*·\s*L\d+,(?!.*C1)[^\n]*$")
    if not (dim("attn.wqkv_a") == query + 512 and dim("attn.wqkv_a", "F") == h
            and dim("draft.attn.wq_a") == query and dim("draft.attn.wkv") == 512
            and dim("attn.wq_b") == groups * dim("attn.wo_a", "F") == 64 * 512
            and dim("attn.wo_b", "F") == groups * rank
            and dim("indexer.wq_b") == idx_heads * dim("indexer.wk")
            and (int(idx["E"]), int(idx["F"])) == (idx_heads, 128)
            and dim("compressor.wkv_gate") == 1024 and dim("compressor.wkv") == 512
            and int(moe["G"]) * ep == experts and int(moe["F"]) == h
            and int(moe["E"]) == width * 2 and 0 < k <= experts
            and hc * h == dim("mHC · 混合系数", "F") and hc * (hc + 2) == dim("mHC · 混合系数")):
        raise WorkbookError("V4.1 incompatible projection, indexer, HC or expert dimensions")
    spec = dict(groups=groups, o_rank=rank, q_rank=query, experts=experts, top_k=k,
                shared=width, intermediate=width)
    cfg = dict(hc_mult=hc, index_n_heads=idx_heads, index_topk=int(idx["G"]),
               vocab_size=dim("lm_head") * dim("lm_head", "G"),
               target_layers=dim("draft.main_proj", "F") // h)
    return h, spec, cfg, evidence | {idx_row, moe_row}


def _prompts(rows, lengths):
    """Two page-aligned cache hits can have the same nominal hit percentage."""
    row, item = _find(rows, "A", r"每条新增")
    desc = item["A"]
    sizes = {int(k) * 1024: (int(u), int(v)) for k, u, v in re.findall(
        r"(\d+)K\s*→\s*(\d+)\s*/\s*(\d+)", desc)}
    if not sizes:
        hit = [int(x) for x in re.findall(r"条命中\s*(\d+)", desc)]
        pair = re.search(r"每条新增\s*(\d+)\s*或\s*(\d+)", desc)
        length = _n(desc, r"输入\s*(\d+)")
        if not pair or [length - p for p in hit] != list(map(int, pair.groups())):
            raise WorkbookError(f"V4.1 A{row} inconsistent cache hit and suffix lengths")
        sizes[length] = tuple(length - p for p in hit)
    if set(sizes) != set(lengths) or any(not 0 < n <= l or (l - n) % 256
                                          for l, values in sizes.items() for n in values):
        raise WorkbookError(f"V4.1 A{row} missing input length or invalid cache alignment")
    return row, sizes


def _chunks(length, suffixes, budget):
    # Short prompts supply individual suffixes and also contribute to packed
    # full chunks. Keep a single representative full batch in this case.
    if max(suffixes) < budget:
        size = min(suffixes)
        count, last = divmod(budget, size)
        q = [size] * count + ([last] if last else [])
        yield "packed", q, [length - size] * len(q), length - size
    for n in dict.fromkeys(suffixes):
        start = length - n
        full, tail = divmod(n, budget)
        if full:
            yield "full", [budget], [start], start
        if tail:
            yield "tail", [tail], [length - tail], start


def _parse(rows, variant):
    profile_row, profile = _find(rows, "B", r"^DeepSeek-4\.1-Flash")
    mx = variant == "ds_mxfp4"
    if variant not in ("ds_channel_fp8", "ds_mxfp4") or mx != ("MXFP4" in profile["C"]):
        raise WorkbookError(f"V4.1 incompatible precision {profile['C']} for {variant}")
    inputs, output = profile["D"].upper().split("/")
    lengths = [int(k) * 1024 for k in re.findall(r"(\d+)K", inputs)]
    output_len = _n(output, r"(\d+)K") * 1024
    deploy_row, r = _find(rows, "A", r"^部署\s+SGLang")
    deployment = r["A"]
    tp = _n(deployment, r"TP\s*(\d+)")
    dp = _n(deployment, r"DP\s*(\d+)")
    ep = _n(deployment, r"EP\s*(\d+)")
    page, chunk = _n(deployment, r"page\s*(\d+)"), _n(deployment, r"单卡满块\s*(\d+)")
    if (page != 256 or tp != dp or dp < 1 or not 0 < chunk <= 131072
            or _n(deployment, r"chunk\s*(\d+)") != dp * chunk):
        raise WorkbookError(f"V4.1 A{deploy_row} requires page 256, Attention TP1 and local chunk × DP")
    gamma = _n(profile["G"], r"/\s*(\d+)")
    accept = float(profile["G"].split("/")[0])
    prompt_row, prompts = _prompts(rows, lengths)
    header, _ = _find(rows, "B", r"^整机 BS$")
    batches = [(i, r) for i, r in rows.items() if i > header and r.get("A", "").isdigit()]
    if not batches:
        raise WorkbookError("V4.1 missing per-DP decode sizes")
    candidate_row, candidates = _find(rows, "D", r"分页\s*·\s*稀疏候选")
    blocks = _n(candidates["Q"], r"\[R,(\d+)\]")
    block_size = _n(candidates["Q"], r"≤\s*(\d+)") // blocks
    index_row, index = _find({i: r for i, r in rows.items() if i != candidate_row}, "B", r"^C1\s*·\s*L\d+,")
    source_layer, reuse_layer = map(int, re.findall(r"\d+", index["B"].split("L")[1])[:2])
    for name, ratio, pattern in [
            ("SWA", 0, r"^L\d+[–-]\d+\s*·\s*滑窗$"),
            ("C2", 2, r"滑窗\s*\+\s*C2$"), ("C1", 1, r"滑窗\s*\+\s*C1$"),
            ("DSpark", 0, r"^草稿\s*L\d+[–-]\d+\s*·\s*滑窗$")]:
        row, attn = _find(rows, "B", pattern)
        draft = name == "DSpark"
        h, spec, cfg, evidence = _network(rows, draft, ep)
        evidence.update({row, deploy_row, profile_row})
        if ratio == 1:
            evidence.update({index_row, candidate_row})
        dim = int(attn["G"])
        heads, kv_heads = int(attn["E"]), int(attn["F"])
        layer = _n(attn["B"], r"L(\d+)")
        if (heads, kv_heads, dim) != (64, 1, 512) or attn["H"].replace(" ", "") != "[R,64,512]" or (
                "BF16" not in attn["I"] or "FP8" not in attn["K"] or "BF16" not in attn["K"]
                or "SWA 256" not in attn["L"] or "[L,1,512]" not in attn["J"]
                or (ratio and f"C{ratio} {page // ratio}" not in attn["L"])):
            raise WorkbookError(f"V4.1 H{row}:L{row} inconsistent Attention geometry or dtype")
        if ratio and _n(attn["N"], r"\[R,(\d+)\]") != cfg["index_topk"]:
            raise WorkbookError(f"V4.1 N{row} disagrees with the indexer top-k")
        if ratio == 1 and source_layer != layer:
            raise WorkbookError(f"V4.1 B{row} candidate source does not match the C1 layer range")
        cfg.update(ratio=ratio, candidate_block_size=block_size, candidate_topk_blocks=blocks,
                   swa_indices=_n(attn["M"], r"\[R,(\d+)\]"))
        common = dict(row=row, shape_cell=f"H{row}", dtype_cell=f"I{row}", hidden_size=h,
                      q_heads=heads, kv_heads=kv_heads, head_dim=dim, v_dim=dim,
                      parallel=dict(tp=tp, pp=1, ep=ep, dp=dp, cp=1, attention_tp=1),
                      page_size=page, page_size_source=f"A{deploy_row}", local_chunk_tokens=chunk,
                      draft_tokens=gamma, model_precision=profile["C"], spec_overrides=spec,
                      v41_config=cfg, output_len=output_len, accept_length=accept,
                      index_strategy={0: "swa", 1: "candidate_source", 2: "recompute"}[ratio],
                      index_heads=cfg["index_n_heads"] if ratio else 0, index_topk=cfg["index_topk"] if ratio else 0,
                      index_dim=128 if ratio else 0, compression_ratio=ratio,
                      kv_shape_cell=f"J{row}", kv_dtype_cell=f"K{row}", kv_layout=attn["K"],
                      logical_layer=layer, layer_range=attn["B"],
                      module="dspark_body_0" if draft else f"v41_{name}")
        stage = "D" if draft else "V"
        if stage not in attn["A"] or (not draft and _n(attn["D"], r"P\s*(\d+)") != chunk):
            raise WorkbookError(f"V4.1 D{row} inconsistent stage or local chunk")
        counts = [int(x) for x in re.findall(r"\d+", attn["D"].split(stage)[-1])]
        width = gamma if draft else gamma + 1
        if [int(r["A"]) * width for _, r in batches] != counts:
            raise WorkbookError(f"V4.1 D{row} inconsistent per-DP query counts")
        for length in lengths:
            if not draft:
                for part, query, prefix, hit in _chunks(length, prompts[length], chunk):
                    depth = max(p + q for p, q in zip(prefix, query))
                    case = dict(common, phase="prefill", source_stage="P", input_len=length,
                                batch=len(query), q_len=max(query), history_len=depth,
                                prefix_lens=prefix, query_lens=query, chunk_kind=part,
                                prefix_hit_tokens=hit, source_rows=sorted(evidence | {prompt_row}),
                                history_source=f"A{prompt_row} page-aligned prefix and suffix",
                                differences=["Simulated packed full chunk using repeated short suffixes."]
                                if part == "packed" else [])
                    yield from _paths(case, sum(query), reuse_layer)
            for i, r in batches:
                b = int(r["A"])
                col = "I" if draft else "H"
                if (int(r["B"]) != b * dp or int(r["G"]) != gamma or int(r["D" if draft else "C"]) != b * width
                        or r[col].replace(" ", "") != f"[{b*width},{heads},{dim}]"):
                    raise WorkbookError(f"V4.1 inconsistent decode batch or Q at {col}{i}")
                case = dict(common, phase="dspark" if draft else "target_verify", source_stage=stage,
                            input_len=length, batch=b, q_len=width, batch_cell=f"A{i}", query_cell=f"{col}{i}",
                            source_rows=sorted(evidence | {header, i}),
                            history_len=length + output_len // 2, history_source="input + output // 2",
                            differences=["No measured decode depth. Using the output midpoint."])
                yield from _paths(case, b * width, reuse_layer)


def _paths(case, count, reuse_layer):
    cfg, depth = case["v41_config"], case["history_len"]
    ratio = cfg["ratio"]
    shapes = [[count, case["q_heads"], case["head_dim"]], [depth, 1, 512]]
    if ratio:
        shapes.append([depth // ratio, 1, 512])
    case.update(logical_shapes=shapes, logical_dtypes=["bfloat16"] + ["fp8_e4m3+bf16"] * (len(shapes) - 1),
                kv_len=depth,
                window_index_shape=[count, cfg["swa_indices"]],
                extra_index_shape=[count, cfg["index_topk"]] if ratio else None)
    yield case.copy()
    if ratio == 1 and depth > cfg["candidate_block_size"] * cfg["candidate_topk_blocks"]:
        yield dict(case, module="v41_C1_reuse", logical_layer=reuse_layer, candidate_reuse=True,
                   index_strategy="candidate_reuse")


def cases(rows, variant):
    try:
        yield from _parse(rows, variant)
    except WorkbookError:
        raise
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise WorkbookError(f"{variant} malformed V4.1 size table: {exc}") from exc
