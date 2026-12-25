"""Bindings for the DAS Qwen3.5 and Qwen3-VL modules.

Only the single-layer constructor and its inputs are prepared here. In
particular, Qwen3.5 MTP must execute its own embedding, FC and decoder.
"""

from math import isqrt
from types import SimpleNamespace

from module_specs import layer_spec


# Workbook profiles 07/08 and 11. A short sheet can omit FFN rows entirely.
# The table only fills missing constructor arguments for these exact models.
# Fields: hidden, Q heads, KV heads, experts, top-k, expert width.
_MOE = {
    "qwen3.5-35b-a3b": (2048, 16, 2, 256, 8, 512),
    "qwen3.5-397b": (4096, 32, 2, 512, 10, 1024),
}


def _resolve(case, target):
    model = case["model"].lower().split("/")[-1]
    name = case["module"].lower()
    draft = case["phase"] in ("draft_decode", "draft_extend")
    vision = case["family"] == "vision"
    if model in _MOE and not vision:
        if draft and name == "mtp_layer":
            target.update(module="sglang.srt.models.qwen3_5_mtp", class_name="Qwen3_5ForCausalLMMTP")
        elif not draft and (name.startswith("full_attn_moe_layers") or name in ("full", "gqa")):
            target.update(module="sglang.srt.models.qwen3_5", class_name="Qwen3_5AttentionDecoderLayer")
        else:
            raise ValueError(f"unverified Qwen3.5 module/role: {name}/{case['phase']}")
    elif model == "qwen3-vl-8b" and not draft:
        if vision and name == "vision_blocks":
            target.update(module="sglang.srt.models.qwen3_vl", class_name="Qwen3_VisionBlock")
        elif not vision and name.startswith("dense_layers"):
            target.update(module="sglang.srt.models.qwen3", class_name="Qwen3DecoderLayer")
        else:
            raise ValueError(f"unverified Qwen3-VL module: {name}")
    else:
        raise ValueError(f"no verified native Qwen adapter for {model}/{name}")

    spec = layer_spec(case)
    h, q, k, d = (case[key] for key in ("hidden_size", "q_heads", "kv_heads", "head_dim"))
    target.update(layer_id=0, source_layer_id=0 if vision or draft else 3, input_width=h)
    if case["v_dim"] != d or case["layout"] != "qkv":
        raise ValueError("the native Qwen layer requires equal Q/K/V head dimensions")
    if vision:
        side = isqrt(case["q_len"])
        if (case["phase"] != "prefill" or case["kv_len"] != case["q_len"]
                or case["kv_dtype"] != case["dtype"] or side * side != case["q_len"] or side % 2):
            raise ValueError("vision requires unmasked equal-length Q/K/V and a square 2x2 merge grid")
        if (h, q, k, d, spec["dense"]) != (1152, 16, 16, 72, 4304):
            raise ValueError("unverified Qwen3-VL vision block dimensions")
        target.update(grid_side=side, params=dict(dim=h, num_heads=q, head_size=d,
                                                intermediate_dim=spec["dense"], hidden_act="gelu_pytorch_tanh"),
                      assumptions=["One square spatial grid per image, temporal size 1, merge size 2."])
        return

    # Qwen3_5TextConfig otherwise normalizes omitted scaling to {}, which
    # DAS's rotary_embedding.factory.get_rope rejects as an unknown type.
    params = dict(num_hidden_layers=1, hidden_size=h, num_attention_heads=q,
                  num_key_value_heads=k, head_dim=d, rope_scaling={"rope_type": "default"})
    notes = ["One full-attention layer mapped to cache slot 0, with rank-local heads.",
             "Synthetic text positions use the native text configuration defaults."]
    target.update(params=params, assumptions=notes)
    if model == "qwen3-vl-8b":
        if (h, q, k, d, spec["dense"]) != (4096, 32, 8, 128, 12288):
            raise ValueError("unverified Qwen3-VL text layer dimensions")
        params.update(intermediate_size=spec["dense"])
        notes.append("Representative text layer 3 follows the three visual deepstack additions.")
        return

    if not draft:
        notes.append("Representative layer 3 assumes the first full attention after three linear layers.")
    hidden, heads, kv_heads, experts, top_k, width = _MOE[model]
    tp = case["parallel"]["attention_tp"]
    if (tp < 1 or heads % tp or (h, q, k, d) !=
            (hidden, heads // tp, max(1, kv_heads // tp), 256)):
        raise ValueError(f"Q/K/V geometry disagrees with {model} at attention TP{tp}")
    ops = {op["op_name"]: op for op in case["ops"]}
    if "qkv_proj" in ops:
        weight = ops["qkv_proj"]["input_shapes"][1]
        if weight != [h, 2 * (q + k) * d]:
            raise ValueError("Qwen3.5 gated QKV projection does not match local head counts")
    if "q_rope" in ops and spec["rope"] != 64:
        raise ValueError("Qwen3.5 rotary width disagrees with the verified configuration")
    extra = 0
    if spec["experts"]:
        if (spec["experts"], spec["top_k"], spec["intermediate"]) != (experts, top_k, width):
            raise ValueError("expert count, top-k or intermediate width differs from the native profile")
    else:
        notes.append("Unlisted MoE dimensions use the matching 35B/397B workbook profile.")
        extra += h * experts * (3 * width + 1)
    # Keep the sheet's local shared projection width even for a TP-sharded FFN.
    # The routed expert count comes from the full router, not active expert rows.
    shared = spec["shared"] or width
    if not spec["shared"]:
        extra += 3 * h * shared
    if not spec["gated"]:
        extra += h * q * d
    params.update(full_attention_interval=1, attn_output_gate=True, partial_rotary_factor=0.25,
                  num_experts=experts, num_experts_per_tok=top_k, moe_intermediate_size=width,
                  shared_expert_intermediate_size=shared)
    if draft:
        vocab = spec["embedding"]
        if not spec["mtp"] or not vocab or ops["mtp_fc"]["input_shapes"][1] != [2 * h, h]:
            raise ValueError("missing or inconsistent native MTP embedding/FC input")
        params.update(vocab_size=vocab, tie_word_embeddings=False, num_nextn_predict_layers=1)
        target["vocab_size"] = vocab
        # The estimator already includes the input embedding and FC.
        extra += vocab * h
        notes.append("Native MTP includes its logits processor. Only captured hidden states are returned.")
    target["extra_weight_elements"] = extra


def resolve(case):
    """Resolve the model and role on the HOST without importing SGLang or torch."""
    target = {}
    try:
        _resolve(case, target)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        target["reason"] = f"Qwen native input check: {exc}"
    return target


def build(cls, case, quant_config, prefix):
    """Use the verified class from the selected project, including its own children."""
    params = case["native"]["params"]
    common = dict(quant_config=quant_config, prefix=prefix)
    if case["family"] == "vision":
        return cls(**params, **common)
    if case["native"]["class_name"] == "Qwen3DecoderLayer":
        from sglang.srt.configs.qwen3_vl import Qwen3VLTextConfig as Config
    else:
        from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig as Config
    config = Config(max_position_embeddings=case["max_context"], **params)
    if case["phase"] in ("draft_decode", "draft_extend"):
        return cls(config=config, **common)
    return cls(config=config, layer_id=0, **common)


def _vision_inputs(case, x):
    import torch
    from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel, get_rope, prepare_vision_attention_metadata

    batch, length, dim = case["batch"], case["q_len"], case["head_dim"]
    if x.shape[0] != batch * length:
        raise ValueError("vision token count does not match the image grid")
    # Reuse the native vision encoder's position helper without constructing
    # its other 26 blocks or its patch embeddings.
    side = case["native"]["grid_side"]
    context = SimpleNamespace(
        device=x.device, spatial_merge_size=2, rot_pos_ids=Qwen3VLMoeVisionModel.rot_pos_ids,
        rotary_pos_emb=get_rope(head_size=dim, rotary_dim=dim // 2, max_position=8192,
                                base=10000.0, is_neox_style=True, dtype=x.dtype).to(x.device),
    )
    cos, sin = Qwen3VLMoeVisionModel.rot_pos_emb(context, [[1, side, side]] * batch)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=x.device) * length
    return dict(x=x.unsqueeze(1), cu_seqlens=cu, rotary_pos_emb_cos=cos, rotary_pos_emb_sin=sin,
                forward_metadata=prepare_vision_attention_metadata(cu, device=x.device, max_seqlen=length))


def prepare(layer, case, positions, forward_batch):
    import torch

    x = torch.randn((positions.numel(), case["hidden_size"]), device=positions.device,
                    dtype=getattr(torch, case["dtype"]))
    if case["family"] == "vision":
        return _vision_inputs(case, x)
    if case["phase"] in ("draft_decode", "draft_extend"):
        if forward_batch.spec_info is None:
            raise ValueError("Qwen MTP requires draft worker metadata")
        forward_batch.spec_info.hidden_states = x
        return dict(input_ids=forward_batch.input_ids, draft_hidden=x)
    return dict(hidden_states=x, residual=torch.randn_like(x))


def invoke(layer, inputs, positions, forward_batch):
    if "x" in inputs:
        return layer(**inputs).squeeze(1)
    if "draft_hidden" in inputs:
        result = layer(input_ids=inputs["input_ids"], positions=positions, forward_batch=forward_batch)
        if result.hidden_states is None:
            raise RuntimeError("Qwen MTP needs LAST (decode) or FULL (extend) hidden capture")
        return result.hidden_states
    output = layer(positions=positions, forward_batch=forward_batch, **inputs)
    return output[0] if isinstance(output, tuple) else output
