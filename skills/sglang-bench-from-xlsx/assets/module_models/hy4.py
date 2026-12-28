"""HY4 target decoder. The DFly draft has no counterpart in HYV4 NextN."""

from contextlib import contextmanager
from types import SimpleNamespace

from module_models import glm_dsa


ARCH = "HYV4ForCausalLM"
DSA_FIELDS = glm_dsa.DSA_FIELDS
PAGE = glm_dsa.PAGE
metadata = glm_dsa.metadata
observe = glm_dsa.observe
check_dispatch = glm_dsa.check_dispatch
cache_bytes = glm_dsa.cache_bytes
init_cache = glm_dsa.init_cache
snapshot = glm_dsa.snapshot
prepare_batch = glm_dsa.prepare_batch


def resolve(case):
    """Project one verified HY4 layer to physical cache slot zero."""
    source = case.get("logical_layer")
    if case["phase"] not in ("prefill", "target_verify") or source not in (0, 1, 2):
        raise ValueError("Only HY4 target layers are available. DFly cannot use HYV4 NextN")
    if (case["dtype"], case["kv_dtype"], case["page_size"]) != ("bfloat16", "fp8_e4m3", PAGE):
        raise ValueError("HY4 sizes require BF16, FP8 E4M3 KV and 64-token pages")
    if (case["head_dim"], case["v_dim"], case["kv_heads"], case["index_topk"],
            case["index_head_dim"]) != (576, 512, 1, 2048, 128):
        raise ValueError("Unsupported HY4 absorbed MLA or index dimensions")
    shared = source == 2
    dense = source == 0
    s = case["spec_overrides"]
    p = dict(
        architectures=[ARCH], num_hidden_layers=1, hidden_size=case["hidden_size"],
        num_attention_heads=case["q_heads"], num_key_value_heads=case["q_heads"],
        head_dim=s["nonrope"] + s["rope"],
        q_lora_rank=s["q_rank"], kv_lora_rank=case["v_dim"],
        qk_nope_head_dim=s["nonrope"], qk_rope_head_dim=s["rope"],
        v_head_dim=s["o_width"], index_head_dim=case["index_head_dim"],
        index_n_heads=case["index_n_heads"], index_topk=case["index_topk"],
        enable_ihc=True, hc_mult=4, gated_mla=True, gating_type="elementwise",
        learnable_sink=True, mlp_layer_types=["dense" if dense else "sparse"],
        layer_types=["deepseek_sparse_attention"], indexer_types=["shared" if shared else "full"],
        **case["ffn_config"],
    )
    # HYV4Config uses an indexer at 0 and 1,5,... and shares in between.
    # Validate both the worksheet count here and the actual native schedule in build.
    count = case["source_layer_count"]
    if count < 3 or 1 + len(range(1, count, 4)) != case["full_indexer_layers"]:
        raise ValueError("The HY4 full-indexer count disagrees with the native layer schedule")
    hidden = p["hidden_size"]
    extra = hidden * p["num_attention_heads"] * p["v_head_dim"]
    if not shared:
        extra += p["q_lora_rank"] * p["index_n_heads"] * p["index_head_dim"]
        extra += hidden * (p["index_n_heads"] + p["index_head_dim"])
    assumptions = [
        f"HYV4 source L{source} runs in physical slot 0 with native iHC, sink and gated MLA.",
        "Synthetic hidden states and KV. Dummy BF16 weights replace checkpoint Block FP8. "
        "EP1 local routing, no CP8 ZigZag collectives or CPU weight offload.",
        "DAS selects the device-specific sink-compatible FlashMLA entry. "
        "HCU and H200 may use different kernels.",
    ]
    if shared:
        assumptions.append("Reuse synthetic causal top-k in the active DSA address space. "
                           "No indexer is evaluated in this layer.")
    if case["phase"] == "target_verify":
        assumptions.append("The target receives a synthetic causal EagleVerifyInput with "
                           "the worksheet verify width. The DFly draft does not run.")
    return dict(module="sglang.srt.models.hunyuan_v4", class_name="HYV4DecoderLayer",
                params=p, layer_id=0, source_layer_id=source, shared_topk=shared,
                assumptions=assumptions, input_width=hidden, extra_weight_elements=extra)


def model_config(case):
    # The external loader uses its ordinary tokenizer-free config carrier.
    # Only the selected layer's metadata controls physical cache allocation.
    return dict(case["native"]["params"])


@contextmanager
def registration(case, registry, entry_cls):
    original = registry.models.get(ARCH)
    if original is None:
        raise NotImplementedError(f"Missing {ARCH} in the SGLang registry")
    try:
        registry.models[ARCH] = entry_cls
        if registry.resolve_model_cls([ARCH])[0] is not entry_cls:
            raise RuntimeError("SGLang failed to bind the HY4 single-layer wrapper")
        yield
    finally:
        registry.models[ARCH] = original


def _check_sinks(case):
    if (case.get("dsa_prefill_backend") not in (None, "flashmla_sparse")
            or case.get("dsa_decode_backend") not in (None, "flashmla_kv", "flashmla_sparse")):
        raise NotImplementedError("HY4 learnable attention sinks require flashmla_sparse "
                                  "or HCU flashmla_kv decode. Omit DSA overrides.")


def options(case, options):
    _check_sinks(case)
    glm_dsa.options(case, options)


def check_resolved(cfg, options):
    glm_dsa.check_resolved(cfg, options)
    _check_sinks({key: getattr(cfg, key) for key in DSA_FIELDS})


def preflight(case):
    _check_sinks(case)
    from sglang.srt.utils import is_hcu

    # Validate capabilities only. Leave omitted ServerArgs to the native resolver.
    expected = "flashmla_kv" if is_hcu() else "flashmla_sparse"
    if case.get("dsa_decode_backend") not in (None, expected):
        raise NotImplementedError(f"HY4 FP8 sinks require {expected} decode on this platform")
    glm_dsa.preflight(dict(case, dsa_prefill_backend="flashmla_sparse", dsa_decode_backend=expected))


def attention_targets(phase, case=None):
    case = case or {}
    if phase == "prefill":
        return glm_dsa.attention_targets(phase, dict(case, dsa_prefill_backend="flashmla_sparse"))
    if phase != "target_verify":
        return []
    requested = case.get("dsa_decode_backend")
    providers = (requested,) if requested else ("flashmla_sparse", "flashmla_kv")
    return [t for impl in providers for t in
            glm_dsa.attention_targets(phase, dict(case, dsa_decode_backend=impl))]


def build(cls, case, quant_config, prefix):
    from sglang.srt.configs.hy_v4 import HYV4Config
    from sglang.srt.layers.layer_boundary import get_attn_tp_context

    native = case["native"]
    params, src = native["params"], native["source_layer_id"]
    # Validate the complete configuration before slicing. HYV4Config rightfully
    # disallows a shared indexer at L0 of an entire model. An isolated L2 gets
    # its carried indices at the wrapper boundary, without constructing L0-L1.
    per_layer = ("mlp_layer_types", "indexer_types", "layer_types")
    # HYV4Config computes its own rotary head_dim. The loader carrier uses the
    # expanded Q/K width, and absorbed MLA (576) is checked at dispatch time.
    source = {k: v for k, v in params.items() if k not in (*per_layer, "head_dim")}
    source.update(num_hidden_layers=case["source_layer_count"],
                  max_position_embeddings=case["max_context"])
    config = HYV4Config(**source)
    if config.indexer_types.count("full") != case["full_indexer_layers"]:
        raise NotImplementedError("Installed HY4 indexer schedule differs from the worksheet")
    for key in per_layer:
        values = getattr(config, key)
        if values[src] != params[key][0]:
            raise NotImplementedError(f"HY4 L{src} does not match {key}={params[key][0]}")
        setattr(config, key, [values[src]])
    config.num_hidden_layers = 1
    config.first_k_dense_replace = int(src == 0)
    layer = cls(config=config, layer_id=0, quant_config=quant_config, prefix=prefix)
    get_attn_tp_context().init_context(config.q_lora_rank, is_dsa=True)
    if bool(layer.self_attn.skip_topk) != native["shared_topk"]:
        raise NotImplementedError("HY4 did not bind the requested indexer role")
    return layer


def post_load_weights(layer, case):
    from sglang.srt.models.deepseek_common.deepseek_weight_loader import DeepseekV2WeightLoaderMixin

    owner = SimpleNamespace(model=SimpleNamespace(start_layer=0, end_layer=1, layers=[layer]),
                            config=SimpleNamespace(**case["native"]["params"]),
                            quant_config=layer.self_attn.quant_config)
    DeepseekV2WeightLoaderMixin.post_load_weights(owner)


def validate(runner, case, options):
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    b, pool, attn = runner.attn_backend, runner.token_to_kv_pool, runner.model.layer.self_attn
    if not isinstance(pool, DSATokenToKVPool) or pool.kv_cache_dim != 656 or pool.page_size != PAGE:
        raise NotImplementedError("HY4 requires the scaled 656-byte FlashMLA cache")
    if not hasattr(attn, "learnable_sink_param") or not hasattr(attn, "linear_gate"):
        raise NotImplementedError("Missing HY4 learnable sink or MLA gate")
    if not case["native"]["shared_topk"]:
        return glm_dsa.validate(runner, case, options)
    if (not b.use_dsa or b.dsa_index_topk != case["index_topk"]
            or b.num_q_heads != case["q_heads"] or b.token_to_kv_pool is not pool
            or not attn.skip_topk or attn.indexer is not None):
        raise NotImplementedError("Expected HY4 shared DSA indices without a local indexer")
    width = options.get("speculative_num_draft_tokens")
    if width and (b.topk != 1 or b.speculative_num_draft_tokens != width):
        raise RuntimeError("HY4 verify width changed during initialization")


def prepare(layer, case, positions, forward_batch):
    import torch
    from sglang.srt.utils.common import BumpAllocator

    p = case["native"]["params"]
    shape = [positions.numel(), p["hidden_size"]]
    if case["native"]["source_layer_id"]:
        shape.insert(1, p["hc_mult"])
    hidden = torch.randn(shape, dtype=torch.bfloat16, device=positions.device)
    if any(w is None or w.dtype != hidden.dtype for w in (layer.self_attn.w_kc, layer.self_attn.w_vc)):
        raise NotImplementedError("Expected native HY4 BF16 absorbed K/V projections")
    previous = glm_dsa.carried_indices(case, forward_batch) if case["native"]["shared_topk"] else None
    if case["native"]["shared_topk"] and (previous is None or list(previous.shape)
                                          != [positions.numel(), p["index_topk"]]):
        raise RuntimeError("Missing HY4 carried top-k indices")
    return dict(hidden_states=hidden, prev_topk_indices=previous,
                zero_allocator=BumpAllocator(buffer_size=2, dtype=torch.float32, device=positions.device))


def invoke(layer, inputs, positions, forward_batch):
    from sglang.srt.layers.layer_boundary.residual import batch

    batch.start(forward_batch)
    try:
        hidden, _ = layer(positions=positions, forward_batch=forward_batch, **inputs)
        # The native iHC FFN update writes the widened stream at stage exit.
        return batch.take_output(hidden, forward_batch)
    finally:
        batch.clear(forward_batch)
