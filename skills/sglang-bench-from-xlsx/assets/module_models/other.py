"""DAS native boundaries for HYV3, Kimi and GLM-5 DSA.

Only the device worker imports model code. The worksheet describes the
constructor dimensions and input state. All layer computation stays in DAS.
"""

from types import SimpleNamespace

from module_models import glm_dsa
from module_specs import layer_spec


_MODELS = "sglang.srt.models."
_DENSE = {"dense_layers_decode", "dense_layers_prefill"}
_MOE = {"moe_layers_decode", "moe_layers_prefill"}


def _check_weight(ops, name, rows, columns):
    shapes = ops.get(name, {}).get("input_shapes") or []
    if len(shapes) < 2 or shapes[1] != [rows, columns]:
        raise ValueError(f"{name} requires a [{rows}, {columns}] weight in worksheet layout")


def _configure(case, native):
    ops = {op["op_name"]: op for op in case["ops"]}
    spec = layer_spec(case)
    hidden, dim = case["hidden_size"], case["head_dim"]
    heads, kv = case["q_heads"], case["kv_heads"]
    module = case["module"]
    if min(hidden, dim, heads, kv) < 1 or heads % kv:
        raise ValueError("invalid native layer dimensions")
    # One physical cache layer. first_k_dense_replace below selects the branch
    # at slot zero that the representative source layer would have taken.
    conf = dict(
        num_hidden_layers=1, hidden_size=hidden, num_attention_heads=heads,
        num_key_value_heads=kv, head_dim=dim, hidden_act="silu",
        rms_norm_eps=1e-6, rope_theta=10000.0, rope_scaling=None,
    )
    notes = ["Single cache slot 0. RoPE base 10000 and norm epsilon 1e-6 are "
             "wrapper defaults when no checkpoint config is loaded."]
    previous = case.get("previous_op") or {}
    source_layer_id = 0
    if module in _MOE:
        source_layer_id = (previous.get("layer_count") or 1) if previous.get("module") in _DENSE else 1
    native.update(params=conf, layer_id=0, source_layer_id=source_layer_id,
                  input_width=hidden, assumptions=notes)
    if case.get("variant") == "glm_5_3":
        glm_dsa.configure_sizes(case, native, spec)
        return
    if module == "eagle3_mha" and case["family"] == "kimi":
        # The Kimi table specifies a concatenated MHA draft. The distinct
        # kimi_k25_eagle3.Eagle3MLADecoderLayer uses latent KV instead.
        if (case["phase"] not in ("draft_decode", "draft_extend")
                or not spec["eagle"] or case["v_dim"] != dim):
            raise ValueError("unsupported EAGLE3 attention layout or phase")
        _check_weight(ops, "eagle3_qkv_proj", 2 * hidden, (heads + 2 * kv) * dim)
        _check_weight(ops, "eagle3_o_proj", heads * dim, hidden)
        if spec["input_width"] != 2 * hidden:
            raise ValueError("EAGLE3 input layer requires concatenated width 2 * hidden_size")
        size = case.get("eagle_intermediate_size")
        if not size or size < 1:
            raise ValueError("missing EAGLE3 parent intermediate size from eagle3_down_proj")
        conf.update(model_type="llama", intermediate_size=size)
        native.update(input_width=2 * hidden, parent_module=_MODELS + "llama_eagle3",
                      extra_weight_elements=3 * hidden * size)
        notes.append(
            "EAGLE3 MHA inferred from separate fusion, 2H QKV and H output. "
            "Only the native input decoder's self_attn spans this worksheet module.")
        return

    nextn = module == "nextn_moe_layer"
    if module not in _DENSE | _MOE and not (nextn and case["family"] in ("hy3", "glm")):
        raise ValueError(f"unmapped native module {module}")
    if nextn != (case["phase"] in ("draft_decode", "draft_extend")):
        raise ValueError(f"inconsistent draft role for {module}")
    moe = module in _MOE or nextn
    if moe != bool(spec["experts"]) or not (spec["intermediate"] if moe else spec["dense"]):
        raise ValueError(f"{module} missing native FFN or MoE dimensions")
    if moe and not 0 < spec["top_k"] <= spec["experts"]:
        raise ValueError(f"invalid top-k for {module}")
    conf.update(first_k_dense_replace=int(not moe), intermediate_size=spec["dense"],
                moe_intermediate_size=spec["intermediate"], num_experts_per_tok=spec["top_k"])
    if moe:
        # Both native constructors express shared width as an integer number
        # of experts. A TP slice in the sheet can be smaller than one expert.
        width, size = spec["shared"], spec["intermediate"]
        if width <= 0 or (width != size and width * case["parallel"]["tp"] != size):
            raise ValueError("cannot map shared MLP width to one native shared expert")
        if width != size:
            native["extra_weight_elements"] = 3 * hidden * (size - width)
            notes.append(
                f"Native EP1 uses one {size}-wide shared expert. The TP slice is {width}.")
        notes.append("Dummy routing uses one expert group and unit routing scale.")
    if case["family"] == "hy3":
        if case["v_dim"] != dim:
            raise ValueError("HYV3 requires equal Q/K/V head dimensions")
        _check_weight(ops, "qkv_proj", hidden, (heads + 2 * kv) * dim)
        _check_weight(ops, "o_proj", heads * dim, hidden)
        conf.update(architectures=["HYV3ForCausalLMNextN" if nextn else "HYV3ForCausalLM"],
                    use_qk_norm=spec["normalize"], num_experts=spec["experts"],
                    num_shared_experts=int(moe), route_norm=True, router_scaling_factor=1.0)
        if nextn:
            native.update(parent_module=_MODELS + "hunyuan_v3_nextn")
            notes.append(
                "HYV3ModelNextN.decoder starts after the separate nextn_fusion projection.")
        return

    # GLM DSA and the Kimi text backbone share DeepseekV2DecoderLayer.
    # Derive the projected (unabsorbed) Q/K/V widths from the weight axes.
    if not spec["mla"] or kv != 1 or dim != case["v_dim"] + spec["rope"]:
        raise ValueError("expected latent KV plus the shared rotary key")
    _check_weight(ops, "fused_qkv_a_proj", hidden, spec["q_rank"] + dim)
    _check_weight(ops, "q_b_proj", spec["q_rank"], heads * (spec["nonrope"] + spec["rope"]))
    _check_weight(ops, "o_proj", heads * spec["o_width"], hidden)
    if "kv_b_proj" in ops:
        _check_weight(ops, "kv_b_proj", case["v_dim"], heads * (spec["nonrope"] + spec["o_width"]))
    conf.update(architectures=["DeepseekV3ForCausalLM"], q_lora_rank=spec["q_rank"],
                kv_lora_rank=case["v_dim"], qk_nope_head_dim=spec["nonrope"],
                qk_rope_head_dim=spec["rope"], v_head_dim=spec["o_width"],
                n_routed_experts=spec["experts"] or None, n_shared_experts=int(moe),
                moe_layer_freq=1, num_hash_layers=0, norm_topk_prob=True, n_group=1, topk_group=1,
                topk_method="noaux_tc", scoring_func="sigmoid", routed_scaling_factor=1.0)
    if case["family"] == "glm":
        glm_dsa.configure(case, native, ops)
        return
    native.update(parent_module=_MODELS + "kimi_k25")
    notes.append(
        "Kimi K2.6 uses the KimiK25 text backbone. Native dispatch may use "
        "expanded MHA or absorbed MLA depending on the prefix and backend.")


def resolve(case):
    """Resolve the module containing the target, independent of the op's name."""
    family = case["family"]
    if family == "glm":
        native = glm_dsa.resolve(case)
    elif family == "hy3":
        native = dict(module=_MODELS + "hunyuan_v3", class_name="HYV3DecoderLayer")
    elif family == "kimi" and case["module"] == "eagle3_mha":
        native = dict(module=_MODELS + "llama", class_name="LlamaAttention")
    elif family == "kimi":
        native = dict(module=_MODELS + "deepseek_v2", class_name="DeepseekV2DecoderLayer")
    else:
        return dict(reason=f"unmapped SGLang model family {family}")
    try:
        _configure(case, native)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        native["reason"] = f"{native['class_name']} input contract: {exc}"
    return native


def build(cls, case, quant_config, prefix):
    """Use DAS constructors, including the EAGLE3 parent that binds 2H QKV."""
    native = case["native"]
    config = SimpleNamespace(**native["params"], max_position_embeddings=case["max_context"])
    args = dict(config=config, layer_id=0, quant_config=quant_config, prefix=prefix)
    if case["module"] == "eagle3_mha":
        from sglang.srt.models.llama_eagle3 import LlamaDecoderLayer

        attn = LlamaDecoderLayer(**args).self_attn
        if type(attn) is not cls:
            raise NotImplementedError("EAGLE3 input decoder did not construct LlamaAttention")
        return attn
    if case["family"] == "glm":
        args["is_nextn"] = case["module"] == "nextn_moe_layer"
    layer = cls(**args)
    if case["family"] in ("kimi", "glm"):
        if native.get("source", {}).get("layer_stack"):
            from sglang.srt.layers.layer_boundary import get_attn_tp_context
        else:
            from sglang.srt.layers.communicator import get_attn_tp_context

        get_attn_tp_context().init_context(config.q_lora_rank, is_dsa=case["family"] == "glm")
    return layer


def post_load_weights(layer, case):
    """Let the original MLA weight loader derive the absorbed K/V weights."""
    if case["native"]["class_name"] != "DeepseekV2DecoderLayer":
        return
    from sglang.srt.models.deepseek_common.deepseek_weight_loader import DeepseekV2WeightLoaderMixin

    model = SimpleNamespace(start_layer=0, end_layer=1, layers=[layer], decoder=layer)
    owner = SimpleNamespace(model=model, config=layer.config,
                            quant_config=layer.self_attn.quant_config)
    DeepseekV2WeightLoaderMixin.post_load_weights(owner, is_nextn=case["module"] == "nextn_moe_layer")


def prepare(layer, case, positions, forward_batch):
    import torch

    native = case["native"]
    hidden = torch.randn((positions.numel(), native["input_width"]),
                         device=positions.device, dtype=getattr(torch, case["dtype"]))
    inputs = dict(hidden_states=hidden)
    if case["module"] != "eagle3_mha":
        inputs["residual"] = torch.randn_like(hidden) if native["source_layer_id"] else None
    if native["class_name"] == "DeepseekV2DecoderLayer":
        from sglang.srt.utils.common import BumpAllocator

        # DAS uses this scratch for FP8 quantization of its projection
        # weights. Dummy BF16 projections consume no scratch. Keep allocation
        # out of the measured forward and refuse unverified quantized weights.
        weights = (layer.self_attn.w_kc, layer.self_attn.w_vc)
        if any(w is None or w.dtype != hidden.dtype for w in weights):
            raise NotImplementedError("native MLA wrapper requires matching dummy projection dtype")
        inputs["zero_allocator"] = BumpAllocator(buffer_size=4 if forward_batch.can_run_tbo else 2,
                                                dtype=torch.float32, device=positions.device)
        if case.get("variant") == "glm_5_3" and case["index_strategy"] == "reuse":
            inputs["prev_topk_indices"] = glm_dsa.carried_indices(case, forward_batch)
    return inputs


def invoke(layer, inputs, positions, forward_batch):
    output = layer(positions=positions, forward_batch=forward_batch, **inputs)
    # DeepSeek V2 now returns (hidden_states, topk_indices). EAGLE3
    # LlamaAttention returns the tensor directly.
    return output[0] if isinstance(output, tuple) else output
