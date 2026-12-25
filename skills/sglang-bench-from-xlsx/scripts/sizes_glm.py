"""GLM-5.3 size sheet. Resolve per-DP MLA rows independently of FFN gather sizes."""

import re

from module_workbook import WorkbookError


_PHASE = {"P": "prefill", "P′": "prefill", "V": "target_verify",
          "D": "draft_decode", "E": "draft_extend"}


def _require(condition, location, detail):
    if not condition:
        raise WorkbookError(f"GLM-5.3 size {location}: {detail}")


def _match(pattern, text, location):
    m = re.search(pattern, text)
    _require(m, location, f"expected {pattern}")
    return m


def _shape(text, r, cell):
    fields = _match(r"\[([\d,R\s]+)\]", text, cell)[1].split(",")
    return [r if n.strip() == "R" else int(n) for n in fields]


def _inputs(rows, row, n):
    c = rows[row]
    h, kv = int(c["E"]), int(c["F"])
    dim, value = map(int, c["G"].split())
    q, pool, idx, lengths, output = [_shape(c[k], n, f"{k}{row}") for k in "HJMNP"]
    _require(q == [n, 1, h, dim] and output == [n, 1, h, value] and lengths == [n]
             and idx == [n, 1, 2048] and pool[1:] == [64, kv, 656]
             and (dim, value, kv) == (576, 512, 1), f"H{row}:P{row}", "inconsistent MLA shapes")
    _require(c["I"].split() == ["BF16", "/", "BF16"] and "E4M3" in c["J"]
             and "E4M3" in c["K"] and "BF16" in c["K"] and "INT32" in c["M"] and "INT32" in c["N"],
             f"I{row}:N{row}", "unsupported MLA dtypes")
    return dict(q_heads=h, kv_heads=kv, head_dim=dim, v_dim=value, page_size=pool[1],
                kv_len=idx[-1], layout="absorbed_mla", shape_cell=f"H{row}", dtype_cell=f"I{row}",
                logical_shapes=[q, pool, idx, lengths],
                logical_dtypes=["bfloat16", "float8_e4m3fn", "int32", "int32"],
                output_shape=output, physical_kv_shape=pool, kv_slot_bytes=pool[-1],
                kv_layout=c["L"], kv_scale=c["O"], attention_api="flash_mla_with_kvcache",
                shape_cells=[f"{k}{row}" for k in "HJMN"], dtype_cells=[f"{k}{row}" for k in "IKMN"])


def _prefill(length, hit, n, capacity, sample):
    """Pack suffixes into one chunk. End a short chunk at the last prompt boundary."""
    step = length - hit
    _require(0 < n <= capacity and step > 0, "Prefill", "invalid per-rank chunk or cached prefix")
    cursor = (-n) % step
    # A measured full chunk may start inside an earlier request. Its concatenated
    # index-K rows determine the first prefix independently of the page budget.
    if sample and n == sample[0] and hit < sample[1] // 2 <= length:
        cursor = sample[1] - n - 2 * hit
        _require(0 <= cursor < step and step < cursor + n <= 2 * step,
                 "MQA", "inconsistent packed K length")
    prefix, query = [], []
    while n:
        take = min(n, step - cursor)
        prefix.append(hit + cursor)
        query.append(take)
        n -= take
        cursor = 0
    return dict(batch=len(query), q_len=max(query), query_lens=query, prefix_lens=prefix,
                history_len=max(p + q for p, q in zip(prefix, query)))


def _cases(rows):
    def find(key, value):
        found = [i for i, cells in rows.items() if value in cells.get(key, "")]
        _require(len(found) == 1, value, "missing or ambiguous source row")
        return found[0]

    deployment = find("A", "Attention DP")
    cfg = rows[deployment]["A"]

    def size(pattern):
        return int(_match(pattern, cfg, f"A{deployment}")[1])

    dp, tp, ep = size(r"Attention DP\s*(\d+)"), size(r"TP\s*(\d+)"), size(r"EP\s*(\d+)")
    chunk, capacity = size(r"chunk\s*(\d+)"), size(r"每 DP\s*(\d+)")
    draft, verify = size(r"EAGLE\s*(\d+)"), size(r"(\d+)\s*个验证位置")
    _require(tp == dp and capacity * dp == chunk and draft + 1 == verify and "Top1" in cfg,
             f"A{deployment}", "expected per-DP attention, local chunk and EAGLE Top1 widths")
    index = find("A", "草稿 D 复用索引")
    policy = rows[index]["A"]
    first, period = map(int, _match(r"L(\d+)\s*起每隔\s*(\d+)\s*层", policy, f"A{index}").groups())
    dense = find("A", "为稠密 FFN")
    boundary = int(_match(r"L0[–-](\d+)", rows[dense]["A"], f"A{dense}")[1]) + 1
    _require((boundary, first, period) == (3, 6, 4) and "L0、1、2" in policy,
             f"A{index}", "unrecognized full / shared indexer pattern")
    scene = find("A", "模拟接收长度")
    accept = float(_match(r"模拟接收长度\s*([\d.]+)", rows[scene]["A"], f"A{scene}")[1])
    pool_row = find("A", "每卡 KV 上限")
    memory, limit = _match(r"显存比例\s*([\d.]+).*?每卡 KV 上限\s*(\d+)",
                           rows[pool_row]["A"], f"A{pool_row}").groups()
    scheduling = find("A", "每 DP · b")
    batches = [i for i in sorted(rows) if i > scheduling and rows[i].get("A", "").isdigit()]
    _require(batches, f"A{scheduling}", "missing per-DP batch table")
    prefill = {}
    for i, c in rows.items():
        m = re.search(r"(\d+K)\s+输入\s*(\d+)，命中\s*(\d+).*?新增\s*(\d+)，输出\s*(\d+).*?行数\s*([\d, ]+)", c.get("A", ""))
        if m:
            length, hit, suffix, output = map(int, m.groups()[1:5])
            _require(hit + suffix == length and hit % 64 == 0 and length == int(m[1][:-1]) * 1024,
                     f"A{i}", "cache hit and new tokens do not match prompt")
            prefill[m[1]] = (i, length, hit, output, list(map(int, m[6].split(","))))
    _require(set(prefill) == {"16K", "110K"}, "Prefill", "missing per-request prefix records")
    sample_row = find("A", "每次传入拼接后的")
    sample = tuple(map(int, _match(r"同一层的\s*(\d+).*?拼接后的\s*(\d+)", rows[sample_row]["A"],
                                   f"A{sample_row}").groups()))
    projection = {name: find("B", name) for name in ("attn.fused_qkv_a_proj", "attn.q_b_proj",
                  "attn.indexer.wq_b", "attn.indexer.wk_weights_proj", "attn.o_proj",
                  "attn.w_kc", "attn.w_vc", "mlp.down_proj", "mlp.shared_experts.down_proj", "eh_proj")}
    gate = next((i for i, c in rows.items() if c.get("B") == "mlp.gate" and "P" in c["A"]), None)
    down = next((i for i, c in rows.items() if c.get("B", "").startswith("W2")), None)
    _require(gate and down, "MoE", "missing router or expert down projection")

    def axis(name, col):
        return int(rows[projection[name]][col])

    hidden, rank = axis("attn.fused_qkv_a_proj", "F"), axis("attn.q_b_proj", "F")
    nonrope, width = axis("attn.w_kc", "F"), axis("attn.w_vc", "E")
    experts = int(rows[gate]["E"])
    top_k = int(_match(r"选\s*(\d+)", rows[gate]["Q"], f"Q{gate}")[1])
    _require(int(rows[down]["G"]) * ep == experts and axis("eh_proj", "F") == 2 * hidden
             and axis("eh_proj", "E") == hidden, f"B{gate}", "EP or NextN projection mismatch")
    attention = [(i, c) for i, c in rows.items() if c.get("A") in _PHASE
                 and "".join(c.get("C", "").split()) == "flash_mla_with_kvcache"]
    _require(sorted(c["A"] for _, c in attention) == sorted(_PHASE), "Attention", "expected P/P′/V/D/E rows")
    for row, cell in attention:
        stage = cell["A"]
        phase = _PHASE[stage]
        main = stage in ("P", "V")
        _require(("主模型" if main else "草稿") in cell["B"], f"B{row}", "unexpected model role")
        roles = ([("dense_layers", 0), ("moe_layers", first), ("moe_layers_reuse", boundary)]
                 if main else [("nextn_moe_layer", 0)])
        for label, (cache_row, length, hit, output, chunks) in prefill.items():
            model_row = find("D", label + "/1K")
            precision = rows[model_row]["C"]
            # D consumes a previous top-k rather than making an MQA call.
            # Its indexer has the same dimensions as the draft prefill layer.
            score_stage = ("P′" if stage == "D" else stage) + " · " + label
            score = next((i for i, c in rows.items() if c.get("A") == score_stage
                          and "mqa_logits" in c.get("C", "")), None)
            _require(score, score_stage, "missing MQA dimensions")
            heads, dim, topk = (int(rows[score][k]) for k in "EFG")
            _require(axis("attn.indexer.wq_b", "E") == heads * dim and dim == 128 and topk == 2048
                     and axis("attn.indexer.wk_weights_proj", "E") == heads + dim
                     and axis("attn.indexer.wq_b", "F") == rank, f"E{score}", "invalid MQA axes")
            lo, hi = map(int, _match(label + r"\s*·\s*(\d+)[–-](\d+)", cell["Q"], f"Q{row}").groups())
            if phase == "prefill":
                values = _match(label + r"[：:]\s*([\d, ]+)", cell["D"], f"D{row}")[1]
                _require(list(map(int, values.split(","))) == chunks, f"D{row}", "Prefill chunk list differs")
                records = [(n, cache_row) for n in chunks]
            else:
                col = {"V": "C", "D": "D", "E": "E"}[stage]
                available = "K" if label == "16K" else "L"
                records = [(int(rows[i][col]), i) for i in batches if rows[i].get(available, "").isdigit()]
                values = list(map(int, re.findall(r"\d+", cell["D"])))
                _require([n for n, _ in records] == values[:len(records)], f"D{row}", "batch table and R differ")
            for n, src in records:
                fields = _inputs(rows, row, n)
                _require((fields["physical_kv_shape"][0] - 1) * fields["page_size"] == int(limit),
                         f"J{row}", "expected the declared KV capacity and one padding page")
                qh, v = fields["q_heads"], fields["v_dim"]
                rope = fields["head_dim"] - v
                _require(rank + fields["head_dim"] == axis("attn.fused_qkv_a_proj", "E")
                         and qh * width == axis("attn.o_proj", "F")
                         and qh * (nonrope + rope) == axis("attn.q_b_proj", "E")
                         and (qh, v) == (axis("attn.w_kc", "G"), axis("attn.w_kc", "E")),
                         f"E{row}", "Q/K/V dimensions differ from projection weights")
                if phase == "prefill":
                    schedule = _prefill(length, hit, n, capacity, sample if label == "110K" else None)
                else:
                    b = int(rows[src]["A"])
                    q = 1 if stage == "D" else verify
                    _require(b * q == n and b * dp == int(rows[src]["B"]) and int(rows[src]["G"]) == draft,
                             f"A{src}", "inconsistent per-rank query or draft width")
                    schedule = dict(batch=b, q_len=q, history_len=length + output // 2,
                                    substeps=int(rows[src]["F"]) if stage == "D" else 1)
                _require(lo <= schedule["history_len"] <= hi, f"Q{row}", "history outside observed range")
                for module, layer in roles:
                    moe = module != "dense_layers"
                    reuse = module == "moe_layers_reuse" or stage == "D"
                    spec = dict(rope=rope, q_rank=rank, nonrope=nonrope, o_width=width,
                                experts=experts if moe else 0, top_k=top_k if moe else 0,
                                intermediate=int(rows[down]["F"]) if moe else 0,
                                shared=axis("mlp.shared_experts.down_proj", "F") if moe else 0,
                                dense=0 if moe else axis("mlp.down_proj", "F"))
                    evidence = {model_row, deployment, scene, dense, row, index, cache_row, src, pool_row}
                    evidence.update(i for name, i in projection.items() if name.startswith("attn.")
                                    and not name.startswith("attn.indexer."))
                    if not reuse:
                        evidence.update((score, projection["attn.indexer.wq_b"],
                                         projection["attn.indexer.wk_weights_proj"]))
                    if moe:
                        evidence.update((gate, down, projection["mlp.shared_experts.down_proj"]))
                    else:
                        evidence.add(projection["mlp.down_proj"])
                    if not main:
                        evidence.add(projection["eh_proj"])
                    if phase == "prefill" and label == "110K" and n == sample[0]:
                        evidence.add(sample_row)
                    yield dict(row=row, module=module, logical_layer=layer, source_stage=stage, phase=phase,
                               source_rows=sorted(evidence), hidden_size=hidden, input_len=length,
                               local_chunk_tokens=capacity, draft_tokens=draft, accept_length=accept,
                               source_kv_capacity=int(limit), source_mem_fraction_static=float(memory),
                               global_chunk_tokens=chunk, output_len=output,
                               model_precision=precision, index_strategy="reuse" if reuse else "recompute",
                               index_heads=heads, index_dim=dim, index_topk=topk, context_range=[lo, hi],
                               index_source_cell=f"A{index}", prefix_hit_tokens=hit,
                               history_source=f"Q{row} bounds, A{cache_row} prompt and cache",
                               spec_overrides=spec, op_name="sparse_mla_" + ("prefill" if phase == "prefill" else "decode"),
                               parallel=dict(tp=tp, pp=1, ep=ep, dp=dp, cp=1, attention_tp=tp // dp),
                               differences=["Individual query histories and page assignments are synthetic. "
                                            "KV pool page count depends on capacity, not context depth."],
                               **fields, **schedule)


def cases(rows, variant):
    _require(variant == "glm_5_3", variant, "unexpected model variant")
    try:
        yield from _cases(rows)
    except WorkbookError:
        raise
    except (KeyError, ValueError, IndexError) as exc:
        raise WorkbookError(f"GLM-5.3 size: missing or invalid operator record {exc}") from exc
