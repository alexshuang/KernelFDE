"""Read weight axes to size native module inputs, memory and rank-local config."""

def layer_spec(case):
    ops = {o["op_name"]: o for o in case["ops"]}

    def axis(name, default=0, dim=-1):
        shapes = ops.get(name, {}).get("input_shapes") or []
        if len(shapes) < 2 or not shapes[1] or len(shapes[1]) < abs(dim):
            return default
        return shapes[1][dim]

    def feature(name, default):
        s = ops.get(name, {}).get("input_shapes") or []
        return s[0][-1] if s and s[0] else default

    hidden = case["hidden_size"]
    heads, dim, value = case["q_heads"], case["head_dim"], case["v_dim"]
    mla = dim == 576 and value == 512
    vision = case["family"] == "vision"
    eagle = "eagle3_qkv_proj" in ops
    hc = case["family"] == "v4"
    groups = axis("wo_a", 1, -3)
    n_experts = axis("fused_moe_gate")
    size = axis("moe_down", dim=-2)
    if n_experts:
        if not size:
            size = axis("moe_gate_up") // 2
        if not size:
            raise ValueError("missing MoE intermediate size")
    top_k = 0
    for name in ("moe_gate_scoring", "moe_hash_routing", "moe_token_init"):
        shapes = ops.get(name, {}).get("output_shapes") or []
        if shapes and shapes[0] and len(shapes[0]) == 2 and 0 < shapes[0][-1] <= 32:
            top_k = shapes[0][-1]
            break
    if n_experts and not top_k:
        top_k = 6 if hc else 8
    shared = axis("shared_down_proj", dim=-2)
    dense = axis("vit_mlp_fc1") if vision else axis("mlp_down_proj", dim=-2)
    rope = feature("q_rope", feature("eagle3_q_rope", 0 if vision else min(64, dim)))
    q_rank = axis("wq_a", axis("fused_qkv_a_proj", dim) - dim)
    spec = dict(
        vision=vision, eagle=eagle, mla=mla, hc=hc, rope=min(dim, rope),
        gated="attn_gate_sigmoid" in ops, normalize=bool({"q_norm", "qk_norm"} & ops.keys()),
        q_rank=q_rank or (1024 if hc else 1536), nonrope=axis("q_nope_bmm", 128, -2),
        o_width=axis("vb_bmm", 128), groups=groups, o_rank=axis("wo_a", 1024),
        experts=n_experts, top_k=top_k, intermediate=size, shared=shared, dense=dense,
        embedding=axis("embedding_decode", dim=-2) if "mtp_fc" in ops else 0,
        mtp="mtp_fc" in ops, hash_route="moe_hash_routing" in ops,
        input_width=feature("eagle3_qkv_proj", hidden),
        output_width=axis("eagle3_o_proj", hidden), tokens_per_head=heads * value,
    )
    if case.get("format") == "sizes":
        # The projection tables provide named dimensions, not old-style
        # operator rows. Never manufacture weight tensors to infer these.
        spec.update(case.get("spec_overrides", {}))
    return spec


def estimate(case):
    """Estimate actual resident buffers. Allow for page 0 and allocator rounding."""
    d = layer_spec(case)
    h, heads, kv = case["hidden_size"], case["q_heads"], case["kv_heads"]
    dim, v = case["head_dim"], case["v_dim"]
    page = case.get("page_size") or 1
    capacity = max(case["max_context"], case["max_tokens"] + case["max_requests"] * (page - 1),
                   2 * case["max_requests"])
    capacity = ((capacity + page - 1) // page + 1) * page
    if case.get("physical_tokens"):
        capacity = case["physical_tokens"] + page
    elements = 3 * h * (d["experts"] * d["intermediate"] + d["shared"] + d["dense"])
    elements += d["embedding"] * h + int(d["mtp"]) * 2 * h * h + h * d["experts"]
    elements += case.get("native", {}).get("extra_weight_elements", 0)
    if d["hc"]:
        elements += (h + heads * dim) * d["q_rank"] + h * dim
        elements += (heads * dim + h * d["groups"]) * d["o_rank"]
    elif d["mla"]:
        elements += h * (d["q_rank"] + dim + heads * d["o_width"])
        elements += heads * (d["q_rank"] * (d["nonrope"] + d["rope"])
                             + (d["nonrope"] + d["o_width"]) * v)
    else:
        elements += d["input_width"] * (heads * dim * (1 + int(d["gated"])) + kv * (dim + v))
        elements += heads * v * d["output_width"]
    kv_bytes = capacity * kv * (dim if d["mla"] else dim + v) * (1 if "fp8" in case["kv_dtype"] else 2)
    if case["family"] == "v4":
        from module_models.deepseek_v4 import cache_bytes
        kv_bytes = cache_bytes(case, capacity)
    elif case["family"] == "glm":
        from module_models.glm_dsa import cache_bytes
        kv_bytes = cache_bytes(case, capacity)
    elif case["family"] == "hy4":
        from module_models.hy4 import cache_bytes
        kv_bytes = cache_bytes(case, capacity)
    work = case["max_queries"] * (heads * dim * 4 + h * max(8, d["top_k"] * 2)) * 2
    return {"weights": elements * 2, "cache": kv_bytes, "activations_workspace_estimate": work,
            "estimated_bytes": elements * 2 + kv_bytes + work,
            "replay_estimate": kv_bytes + work}
