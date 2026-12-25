"""Parse HY4's per-device FlashMLA rows, distinct from its seven GEMM sizes."""

import re

from module_workbook import WorkbookError


def _int(text, pattern, where):
    hit = re.search(pattern, text, re.I)
    if not hit:
        raise WorkbookError(f"HY4 {where}: missing {pattern}")
    return int(hit[1].replace(",", ""))


def _shape(text, where):
    match = re.search(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]", text)
    if not match:
        raise WorkbookError(f"HY4 {where}: missing shape")
    dims = [int(x) for x in match[1].split(",")]
    if min(dims) < 1:
        raise WorkbookError(f"HY4 {where}: invalid tensor dimension")
    return dims


def _find(rows, column, pattern):
    for number, row in rows.items():
        if re.search(pattern, row.get(column, ""), re.I):
            return number, row
    raise WorkbookError(f"HY4: missing {column} {pattern}")


def _dimensions(rows):
    """Use the printed [N,K] and [G,K,N] views, never the GEMM batch list."""
    evidence = {}

    def weight(name):
        n, row = _find(rows, "B", "^" + re.escape(name))
        evidence[name] = f"J{n}"
        return _shape(row.get("J", ""), f"J{n}")

    fused, hidden = weight("attn.fused_qkv_a_proj")
    q_width, q_rank = weight("attn.q_b_proj")
    heads, nonrope, latent = weight("attn.q_nope")
    groups, kv_rank, value = weight("attn.latent")
    rope = fused - q_rank - latent
    dense_width, dense = weight("dense.down_proj")
    shared_width, shared = weight("shared.down_proj")
    experts, gate_width = weight("mlp.gate")
    n, router = _find(rows, "B", r"^mlp\.gate$")
    top_k = _int(router.get("Q", ""), r"选\s*(\d+)", f"Q{n}")
    n, moe = _find(rows, "C", r"mega_moe_impl")
    routed_width, intermediate = _shape(moe.get("K", ""), f"K{n}")
    evidence["moe.down_proj"] = f"K{n}"
    n, idx = _find(rows, "C", "mqa_logits")
    _, index_heads, index_dim = _shape(idx.get("H", ""), f"H{n}")
    full_layers = _int(idx.get("B", ""), r"(\d+)\s*层", f"B{n}")
    evidence["indexer"] = f"H{n}"
    if (not 0 < top_k <= experts or len({hidden, dense_width, gate_width, shared_width,
                                        routed_width}) != 1 or shared != intermediate
            or (groups, kv_rank, q_width) != (heads, latent, heads * (nonrope + rope))
            or weight("attn.linear_gate") != [heads * value, hidden]
            or weight("attn.o_proj") != [hidden, heads * value]
            or weight("indexer.wq_b") != [index_heads * index_dim, q_rank]
            or weight("indexer.wk") != [index_dim + index_heads, hidden]):
        raise WorkbookError("HY4: inconsistent projection, expert or indexer shapes")
    return dict(hidden_size=hidden, q_heads=heads, head_dim=latent + rope, v_dim=latent,
                full_indexer_layers=full_layers, index_head_dim=index_dim,
                index_n_heads=index_heads, projection_cells=evidence,
                ffn_config=dict(intermediate_size=dense, n_routed_experts=experts,
                                n_shared_experts=shared // intermediate, num_experts_per_tok=top_k,
                                moe_intermediate_size=intermediate),
                spec_overrides=dict(rope=rope, nonrope=nonrope, q_rank=q_rank,
                                    o_width=value, dense=dense, experts=experts, top_k=top_k,
                                    shared=shared, intermediate=intermediate, gated=True))


def _cases(rows):
    """Expand a row per real target layer kind and retain unavailable DFly separately."""
    header, cols = _find(rows, "M", r"Target\s*indices")
    if not all(kind in cols.get(col, "").upper() for col, kind in
               (("H", "BF16"), ("M", "INT32"), ("N", "INT32"))):
        raise WorkbookError(f"HY4 row {header}: unsupported Q or index type")
    dep_row, deployment = _find(rows, "A", r"Prefill.*CP\d+")
    description = deployment["A"]
    tp = _int(description, r"TP\s*(\d+)", f"A{dep_row}")
    cp = _int(description, r"CP\s*(\d+)", f"A{dep_row}")
    dp = _int(description, r"DP\s*(\d+)", f"A{dep_row}")
    ep = _int(description, r"EP\s*(\d+)", f"A{dep_row}")
    chunk = _int(description, r"chunk\s*([\d,]+)", f"A{dep_row}")
    local = _int(description, r"单卡满块\s*([\d,]+)", f"A{dep_row}")
    draft = _int(description, r"每轮\s*(\d+)\s*个\s*draft", f"A{dep_row}")
    cache_row, cache = _find(rows, "A", r"KV\s*Cache.*页长")
    input_len = _int(cache["A"], r"输入\s*([\d,]+)", f"A{cache_row}")
    page = _int(cache["A"], r"页长\s*(\d+)", f"A{cache_row}")
    prefix_row, prefix = _find(rows, "A", r"平均命中")
    hit = _int(prefix["A"], r"平均命中\s*([\d,]+)", f"A{prefix_row}")
    sla_row, sla = _find(rows, "B", r"^HY4$")
    output_len = _int(sla.get("D", ""), r"/\s*(\d+)[kK]", f"D{sla_row}") * 1024
    accept_row, accept = _find(rows, "A", r"DFly.*接受长度")
    accepted = re.search(r"接受长度\s*(\d+(?:\.\d+)?)", accept["A"])
    if not accepted or not 1 <= float(accepted[1]) <= draft + 1:
        raise WorkbookError(f"HY4 A{accept_row}: invalid DFly acceptance length")
    if (tp != 1 or min(cp, dp, ep, local, page, draft) < 1 or chunk != cp * local
            or not 0 <= hit < input_len):
        raise WorkbookError(f"HY4 A{dep_row}: inconsistent TP/CP or prefix size")
    dims = _dimensions(rows)
    evidence = {header, dep_row, cache_row, prefix_row, sla_row, accept_row}
    evidence.update(int(cell[1:]) for cell in dims["projection_cells"].values())
    found = False
    for n, row in rows.items():
        entry = row.get("C", "").strip()
        if entry not in ("flash_mla_sparse_fwd", "flash_mla_with_kvcache"):
            continue
        prefill = entry == "flash_mla_sparse_fwd"
        tail = "尾块" in row.get("A", "")
        q, kv, idx, output = (_shape(row.get(col, ""), f"{col}{n}") for col in "HJMP")
        batch = 1 if prefill else _int(row.get("D", ""), r"^(\d+)$", f"D{n}")
        q_len = q[0] if prefill else draft + 1
        expected = [dims["q_heads"], dims["head_dim"]]
        expected = [q_len, *expected] if prefill else [batch, q_len, *expected]
        if (q != expected or kv != [page, 1, 656] or output != [*q[:-1], dims["v_dim"]]
                or idx != ([q_len, 1, 2048] if prefill else [batch, q_len, 2048])
                or row.get("F") != str(batch * q_len) or row.get("G") != str(q[-2])
                or "FP8" not in row.get("K", "").upper()
                or "E4M3" not in row.get("K", "").upper()
                or "BF16" not in row.get("K", "").upper()):
            raise WorkbookError(f"HY4 H{n}: Q, output, FP8 KV or target index mismatch")
        if prefill and q_len * cp != ((input_len - hit) % chunk if tail else chunk):
            raise WorkbookError(f"HY4 H{n}: inconsistent CP-local block length")
        if not prefill and row.get("E") != str(batch * dp):
            raise WorkbookError(f"HY4 E{n}: local BS does not match Attention DP")
        layers = 1 + _int(row.get("B", ""), r"L0\s*[–—-]\s*(\d+)", f"B{n}")
        kernel_kv = _shape(row.get("L", ""), f"L{n}")
        if kernel_kv != ([1, dims["head_dim"]] if prefill else kv):
            raise WorkbookError(f"HY4 L{n}: inconsistent FlashMLA KV view")
        # A single-device context cannot recreate ZigZag communication. Use the
        # observed prefix at the first full block and end the tail at input_len.
        depth = (input_len if tail else hit + q_len) if prefill else input_len + output_len // 2
        record = dict(**dims, row=n, op_name=entry, phase="prefill" if prefill else "target_verify",
                      source_stage="P" if prefill else "V", input_len=input_len, output_len=output_len,
                      kv_heads=1, logical_shapes=[q, kernel_kv, idx], logical_dtypes=[
                          "bfloat16", "bfloat16" if prefill else "uint8", "int32"],
                      cache_page_shape=kv, index_topk=idx[-1], source_layer_count=layers,
                      batch=batch, q_len=q_len, history_len=depth, kv_len=idx[-1],
                      parallel=dict(tp=tp, pp=1, ep=ep, dp=1 if prefill else dp,
                                    cp=cp if prefill else 1, attention_tp=tp),
                      page_size=page, local_chunk_tokens=local, draft_tokens=draft,
                      speculative="dfly" if not prefill else None,
                      accept_length=float(accepted[1]), source_rows=sorted(evidence | {n}),
                      model_precision=sla.get("C"), shape_cell=f"H{n}", dtype_cell=f"H{header}",
                      index_cell=f"M{n}", cache_cell=f"J{n}", prefix_cache_tokens=hit,
                      history_source=(f"A{prefix_row} + local Q" if prefill and not tail else
                                      f"A{cache_row}" if prefill else "input + output // 2"),
                      differences=["HY4 H200 trace. Single-device simulated KV and EP1 routing. "
                                   "No CP ZigZag or cross-device cache sharing."])
        if prefill:
            record.update(query_lens=[q_len], prefix_lens=[depth - q_len],
                          chunk_kind="remainder" if tail else "chunk")
        found = True
        for source, module in enumerate(("hy4_dense_full", "hy4_moe_full", "hy4_moe_shared")):
            spec = dims["spec_overrides"].copy()
            if source:
                spec["dense"] = 0
            else:
                spec.update(experts=0, top_k=0, shared=0, intermediate=0)
            yield dict(record, logical_layer=source, module=module, spec_overrides=spec,
                       index_strategy="reuse" if source == 2 else "recompute")
        if not prefill:
            draft_indices = _shape(row.get("N", ""), f"N{n}")
            if draft_indices != [batch, q_len, ((idx[-1] + q_len + 127) // 128) * 128]:
                raise WorkbookError(f"HY4 N{n}: invalid padded DFly index width")
            yield dict(record, phase="draft_decode", source_stage="D", module="hy4_dfly",
                       logical_shapes=[q, kernel_kv, draft_indices], index_cell=f"N{n}",
                       kv_len=draft_indices[-1], index_strategy="reuse",
                       unsupported_reason="DFly D0-4 needs five dense draft layers with shared "
                       "target KV and padded indices. The installed HYV4 NextN MoE is incompatible.")
    if not found:
        raise WorkbookError(f"HY4: missing FlashMLA entries below row {header}")


def cases(rows, variant):
    if variant != "hy4":
        raise WorkbookError(f"Unexpected HY4 variant {variant!r}")
    try:
        yield from _cases(rows)
    except WorkbookError:
        raise
    except (ValueError, KeyError, IndexError) as exc:
        raise WorkbookError(f"HY4: invalid operator row {exc}") from exc
