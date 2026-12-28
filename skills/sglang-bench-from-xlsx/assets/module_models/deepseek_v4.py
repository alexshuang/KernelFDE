"""One original DAS DeepSeek V4 decoder layer or one DSpark stage.

The host resolves dimensions without importing torch or SGLang. The worker
keeps the V4 architecture for DAS config, allocator and backend selection.
Only construction of the outer language model is scoped to the XLSX wrapper.
"""

from contextlib import contextmanager
from copy import copy
from functools import wraps
from importlib import import_module
import re
from types import SimpleNamespace

from module_specs import layer_spec
from module_models.v4_cache import cache_bytes, init_cache, requests, snapshot, swa_ratio

__all__ = ["resolve", "configure", "options", "preflight", "loading", "validate", "build",
           "prepare", "invoke", "post_load_weights", "prepare_batch", "attention_targets",
           "cache_bytes", "init_cache", "requests", "snapshot", "prepare_candidates"]


_ARCH = "DeepseekV4ForCausalLM"
_MODULE = "sglang.srt.models.deepseek_v4"
_BACKENDS = ("DeepseekV4AttnBackend", "DeepseekV4HipRadixBackend")
_TRITON_MODULE = "sglang.kernels.ops.attention.nsa_triton_decode"
_TRITON_FWD = "triton_fp8_attention_fwd"
TRITON_TARGET = f"{_TRITON_MODULE}:{_TRITON_FWD}"
_FUSED = _TRITON_MODULE + ".triton_mla_kernels_decode_fused"
_OPTIMIZED = _TRITON_MODULE + ".triton_mla_kernels_decode_optimized"
_LAUNCHERS = ("fused_gather_attn_decode_dsv4", "fused_gather_attn_decode_dsv4_dual_scope",
              "fused_gather_attn_decode_dsv4_dual_scope_low_overhead")


def resolve(case):
    """Map physical slot zero to a particular original stage and compressor."""
    stage = re.fullmatch(r"dspark_body_(\d+)", case["module"], re.I)
    main = re.fullmatch(r"v4_(hash|moe)_(SWA|CSA|HCA)_(prefill|decode)", case["module"])
    if stage and case["phase"] == "dspark":
        ratio = 0
        native = dict(module=_MODULE + "_dspark", class_name="DSparkV4Stage",
                      parent_module=_MODULE, stage_id=int(stage[1]))
    elif main and case["phase"] in ("prefill", "decode", "target_verify"):
        ratio = {"SWA": 0, "CSA": 4, "HCA": 128}[main[2]]
        native = dict(module=_MODULE, class_name="DeepseekV4DecoderLayer")
    elif (case.get("v41_config") and case["module"] in
          ("v41_SWA", "v41_C1", "v41_C1_reuse", "v41_C2")
          and case["phase"] in ("prefill", "target_verify")):
        ratio = {"v41_SWA": 0, "v41_C2": 2}.get(case["module"], 1)
        native = dict(module=_MODULE, class_name="DeepseekV4DecoderLayer")
    else:
        return dict(reason=f"Unknown V4 layer/phase: {case['module']} / {case['phase']}")
    native.update(layer_id=0, compress_ratio=ratio)
    try:
        _configure(case, native, bool(main and main[1] == "hash"))
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        native["reason"] = f"V4 layer contract: {exc}"
    return native


def _check_v4_ops(case, spec, ratio, hash_route):
    """The original workbook supplies explicit weights for each V4 path."""
    ops = {op["op_name"]: op for op in case["ops"]}
    h, heads = case["hidden_size"], case["q_heads"]
    groups, rank, q_rank = spec["groups"], spec["o_rank"], spec["q_rank"]
    expected = {
        "wq_a": [h, q_rank], "wq_b": [q_rank, heads * 512], "wkv": [h, 512],
        "wo_a": [groups, heads * 512 // groups, rank], "wo_b": [groups * rank, h],
    }
    if ratio:
        expected["compressor_wkv_gate"] = [h, 2048 if ratio == 4 else 1024]
    for key, axes in expected.items():
        if ops[key]["input_shapes"][1] != axes:
            raise ValueError(f"{key} requires weight {axes}")
    if ("indexer_wq_b" in ops) != (ratio == 4) or ("compressor_wkv_gate" in ops) != bool(ratio):
        raise ValueError("compression/indexer rows disagree with the requested SWA/CSA/HCA layer")
    if spec["hash_route"] != hash_route:
        raise ValueError("hash routing differs from worksheet operator list")
    hc = ops["hc_pre_attn_fused"]["input_shapes"]
    mult = hc[2][0]
    if not mult or hc[0][-1] != h * mult or hc[1] != [h * mult, mult * (mult + 2)]:
        raise ValueError("inconsistent HC pre-projection layout")
    index_heads = ops["indexer_weights_proj"]["input_shapes"][1][-1] if ratio == 4 else 64
    index_topk = 1024 if heads == 128 else 512
    if ratio == 4:
        if ops["indexer_wq_b"]["input_shapes"][1] != [q_rank, index_heads * 128]:
            raise ValueError("inconsistent CSA indexer dimensions")
        if "indexer_topk" in ops:
            index_topk = ops["indexer_topk"]["output_shapes"][0][-1]
        if index_topk not in (512, 1024):
            raise ValueError("DAS C4 indexer requires top-k 512 or 1024")
    vocab = ops["moe_hash_routing"]["input_shapes"][1][0] if hash_route else 129280
    return mult, index_heads, index_topk, vocab


def _configure(case, native, hash_route):
    if case.get("page_size") not in (None, 256):
        raise ValueError("DAS dsv4 requires page_size=256, separately from the 128-token SWA window")
    if not case.get("page_size"):
        case.update(page_size=256, page_size_source="DAS dsv4 GPU physical page")
    if (case["head_dim"], case["v_dim"], case["kv_heads"]) != (512, 512, 1):
        raise ValueError("dsv4 requires MQA with Dq=Dv=512 and one shared KV head")
    if case["dtype"] != "bfloat16" or case["kv_dtype"] not in ("fp8_e4m3", "bfloat16"):
        raise ValueError("expected BF16 activations and FP8 E4M3 or BF16 KV")
    spec = layer_spec(case)
    h, heads = case["hidden_size"], case["q_heads"]
    groups, rank, q_rank = spec["groups"], spec["o_rank"], spec["q_rank"]
    ratio = native["compress_ratio"]
    if heads not in (64, 128) or not groups or heads % groups or spec["rope"] != 64:
        raise ValueError("unsupported grouped O projection, Q head count or RoPE dimension")
    v41 = case.get("v41_config")
    if v41:
        if (ratio != v41["ratio"] or heads != 64 or case["kv_dtype"] != "fp8_e4m3"
                or case["draft_tokens"] != 5 or v41["swa_indices"] != (192 if "stage_id" in native else 128)
                or v41["index_topk"] != 512 or v41["index_n_heads"] != 32):
            raise ValueError("inconsistent V4.1 compressor, SWA window, DSpark or indexer geometry")
        mult = v41["hc_mult"]
        index_heads, index_topk, vocab = v41["index_n_heads"], v41["index_topk"], v41["vocab_size"]
    else:
        mult, index_heads, index_topk, vocab = _check_v4_ops(case, spec, ratio, hash_route)
    size, shared = spec["intermediate"], spec["shared"]
    if not size or size not in (shared, shared * case["parallel"]["tp"]):
        raise ValueError("shared expert width is not one expert or its TP slice")
    if not 0 < spec["top_k"] <= spec["experts"]:
        raise ValueError("invalid expert routing dimensions")
    # Preserve the type of router even though the local cache only has slot 0.
    params = dict(
        architectures=[_ARCH], model_type="deepseek_v4", num_hidden_layers=1,
        hidden_size=h, num_attention_heads=heads, num_key_value_heads=1,
        head_dim=512, v_head_dim=512, q_lora_rank=q_rank, kv_lora_rank=512,
        qk_nope_head_dim=448, qk_rope_head_dim=64, o_groups=groups, o_lora_rank=rank,
        index_head_dim=128, index_n_heads=index_heads, index_topk=index_topk,
        window_size=128, sliding_window=128, compress_ratios=[ratio],
        q_head_norm=True, hc_pre_from_prev_sublayer=False, vision_n_layers=0,
        kv_source_layer_ids=[], index_source_layer_ids=[], candidate_topk_blocks=0,
        candidate_block_size=0, candidate_source_layer_id=-1,
        hc_mult=mult, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-6,
        rope_theta=10000.0, compress_rope_theta=40000.0,
        rope_scaling=dict(rope_type="yarn", factor=1.0, original_max_position_embeddings=65536,
                          beta_fast=32.0, beta_slow=1.0),
        vocab_size=vocab, hidden_act="silu", intermediate_size=size, moe_intermediate_size=size,
        n_routed_experts=spec["experts"], n_shared_experts=1, num_experts_per_tok=spec["top_k"],
        num_hash_layers=int(hash_route), first_k_dense_replace=0, moe_layer_freq=1,
        topk_method="noaux_tc", scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
        norm_topk_prob=True, n_group=8, topk_group=8, tie_word_embeddings=False,
    )
    notes = [
        "Single physical layer 0, local EP1 with a full shared expert and BF16 dummy weights.",
        "Synthetic HC and paged history. DAS V4 defaults for norms, routing scale and RoPE "
        "bases; unit YaRN factor without a checkpoint. Physical page 256, SWA window 128.",
    ]
    extra = 3 * h * (size - shared)
    if v41:
        params.update(model_type="deepseek_v41", q_head_norm=False, hc_pre_from_prev_sublayer=True,
                      kv_source_layer_ids=[0] if ratio else [], index_source_layer_ids=[0] if ratio else [])
        if ratio:
            extra += h * ratio * 512 + q_rank * index_heads * 128 + h * index_heads + 512 * 128
        if ratio == 1:
            params.update(candidate_source_layer_id=0, candidate_topk_blocks=v41["candidate_topk_blocks"],
                          candidate_block_size=v41["candidate_block_size"])
        native.update(logical_layer=case["logical_layer"], candidate_reuse=bool(case.get("candidate_reuse")))
        notes.append(f"V4.1 logical L{case['logical_layer']} mapped to slot 0. {case['model_precision']} "
                     "records checkpoint precision only. No checkpoint quantized MoE or Engram.")
        if case.get("candidate_reuse"):
            notes.append("A separate untimed native C1 source pass supplies the candidate table.")
    elif ratio:
        extra += h * (2048 if ratio == 4 else 1024)
    if ratio == 4:
        extra += q_rank * index_heads * 128 + h * (512 + index_heads)
        if not any(op["op_name"] == "indexer_topk" for op in case["ops"]):
            notes.append(f"Missing top-k row. Using {index_topk} for {heads} Q heads.")
    if "stage_id" in native:
        # Stage 0 owns an upstream target feature projection. The body forward
        # takes already prepared HC streams and does not invoke this projection.
        native.update(num_stages=3, num_target_layers=v41["target_layers"] if v41 else 1)
        if native["stage_id"] >= native["num_stages"]:
            raise ValueError("only the three-stage DSpark body is mapped")
        notes.append("DSpark stage 0 represents three stages with the same SWA shape." if v41 else
                     "Three DSpark stages. One unused target projection input at stage 0.")
        if native["stage_id"] == 0:
            extra += h * h * native["num_target_layers"]
    native.update(params=params, input_width=h * mult, vocab_size=vocab,
                  extra_weight_elements=extra, assumptions=notes)


def configure(case, cfg):
    cfg.update(case["native"]["params"])
    if case["phase"] in ("target_verify", "dspark"):
        cfg.update(dspark_block_size=case["draft_tokens"], dspark_target_layer_ids=[0])
    return cfg


def options(case, options):
    if options["attention_backend"] != "dsv4":
        raise NotImplementedError("Native V4 requires --attention-backend dsv4")
    options.update(page_size=256, kv_cache_dtype=case["kv_dtype"],
                   disable_shared_experts_fusion=True, swa_full_tokens_ratio=swa_ratio(case))
    if case.get("v41_config"):
        # The normal decoder replay optimization clips late layers to a
        # 128-row suffix. Here each case specifies every Q row to execute.
        options["enable_decoder_swa_bounded_replay"] = False
    if case["phase"] in ("target_verify", "dspark"):
        gamma = int(case["draft_tokens"])
        options.update(speculative_algorithm="DSPARK", speculative_num_steps=1,
                       speculative_eagle_topk=1, speculative_dspark_block_size=gamma,
                       speculative_num_draft_tokens=gamma + 1,
                       speculative_draft_model_path=options["model_path"])


def use_hcu_triton():
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_hcu
    return is_hcu() and envs.SGLANG_HACK_FLASHMLA_BACKEND.get() == "triton"


def preflight():
    try:
        from sglang.srt.utils import is_cuda, is_hcu, is_hip
        from sglang.srt.environ import envs
        if not (is_cuda() or is_hip() or is_hcu()):
            raise NotImplementedError("dsv4 requires a supported GPU runtime")
        if envs.SGLANG_HACK_FLASHMLA_BACKEND.get() == "unified_kv_triton":
            raise NotImplementedError("dsv4 single-layer history needs a paged SWA pool")
        if use_hcu_triton():
            # Newer DAS uses a BF16 gather by default on HCU. The FP8 Triton
            # override needs the original paged input. This worker is isolated.
            gather = envs.SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA
            if hasattr(gather, "is_set") and not gather.is_set():
                gather.set(0)
            if gather.get():
                raise NotImplementedError("Triton FP8 requires SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA=0")
            lightop = getattr(envs, "SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER", None)
            if lightop is not None and lightop.is_set() and lightop.get():
                raise NotImplementedError("Triton FP8 conflicts with SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER=1")
        mod = import_module("sglang.srt.layers.attention.deepseek_v4_backend" +
                            ("_hip_radix" if is_hip() and not is_hcu() else ""))
        if not any(hasattr(mod, name) for name in _BACKENDS):
            raise NotImplementedError("Missing DAS dsv4 backend")
        if use_hcu_triton():
            # The native metadata builder still runs before the kernel dispatch.
            if not callable(getattr(import_module("flash_mla"), "get_mla_metadata", None)):
                raise NotImplementedError("Missing flash_mla.get_mla_metadata")
            if not callable(getattr(mod.DeepseekV4AttnBackend, "_call_flash_mla_with_kvcache", None)):
                raise NotImplementedError("Missing DAS dsv4 _call_flash_mla_with_kvcache")
            if not callable(getattr(import_module(_TRITON_MODULE), _TRITON_FWD, None)):
                raise NotImplementedError(f"Missing {TRITON_TARGET}")
        elif is_hcu() or is_cuda():
            package = "flash_mla" if is_hcu() else "sgl_kernel.flash_mla"
            if not callable(getattr(import_module(package), "flash_mla_with_kvcache", None)):
                raise NotImplementedError(f"Missing {package}.flash_mla_with_kvcache")
    except (ImportError, OSError, AttributeError) as exc:
        raise NotImplementedError(f"DAS dsv4 dependency unavailable: {exc}") from exc


@contextmanager
def loading(bench, case, entry_class):
    """Use the native V4 config/allocator, replacing only the model factory."""
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
        SpecAuxHiddenStateConfig,
    )
    from sglang.srt.environ import envs

    original_runner = bench.ModelRunner
    registry = ModelRegistry.models
    original_class = registry.get(_ARCH)
    if original_class is None:
        raise NotImplementedError(f"{_ARCH} is absent from the DAS registry")

    class SingleLayerRunner(original_runner):
        def init_spec_aux_hidden_state(self):
            # There is no sibling to consume captured target hidden states.
            self.spec_aux_config = SpecAuxHiddenStateConfig()

        def init_attention_backends(self):
            # A standalone runner owns its pool: allocating as a regular draft
            # would require a target worker's shared memory_pool_config.
            if case["phase"] == "dspark":
                self.is_draft_worker = True
                self.draft_attention_backend = "dsv4"
            return super().init_attention_backends()

    try:
        registry[_ARCH] = entry_class
        bench.ModelRunner = SingleLayerRunner
        with envs.SGLANG_DSV4_FP4_EXPERTS.override(False):
            yield
    finally:
        bench.ModelRunner = original_runner
        registry[_ARCH] = original_class


def _check_triton_inputs(inputs, ratio, pool):
    q = inputs["q"]
    if (not inputs["is_fp8_kvcache"] or q.ndim != 4 or q.shape[-1] != 512
            or inputs["head_dim_v"] != 512 or ratio not in (0, 1, 2, 4, 128)):
        raise NotImplementedError("HCU Triton MLA requires V4 FP8 KV, 4-D Q and head_dim_v=512")
    # DAS exposes uint8 storage as a float8 view. Preserve page padding and
    # offsets, including those of compressed C4 / C128 pages.
    # The physical SWA page size is independent of the 128-token sliding window.
    extra_width = pool.page_size // ratio if ratio else 0
    for key, index, width in (("k_cache", "indices", pool.swa_page_size),
                              ("extra_k_cache", "extra_indices_in_kvcache", extra_width)):
        cache, indices = inputs.get(key), inputs.get(index)
        if not width and cache is None and indices is None:
            continue
        if (not width or cache is None or cache.element_size() != 1 or cache.ndim != 4
                or tuple(cache.shape[1:]) != (width, 1, 584) or cache.stride(-1) != 1
                or cache.stride(1) != 584 or cache.stride(0) < width * 584):
            raise NotImplementedError(f"Expected packed V4 FP8 {key} [pages,{width},1,584], "
                                      f"got {getattr(cache, 'shape', None)}")
        if indices is None or indices.ndim != 3 or indices.shape[:2] != q.shape[:2]:
            raise NotImplementedError(f"Expected {index} matching V4 Q batch and sequence dimensions")


def _bind_hcu_triton(backend, observed, pool):
    """Override only this runner's last dispatch. Keep DAS input construction intact."""
    if (type(backend).__name__ != "DeepseekV4AttnBackend"
            or not callable(getattr(backend, "_call_flash_mla_with_kvcache", None))):
        raise NotImplementedError("HCU Triton MLA requires the DAS DeepseekV4AttnBackend dispatcher")
    kernels = import_module(_TRITON_MODULE)

    def call(*, input_dict, compress_ratio, layer_id):
        _check_triton_inputs(input_dict, compress_ratio, pool)
        # Resolve the symbol on every call so TritonX controls only the dump pass.
        output = kernels.triton_fp8_attention_fwd(**input_dict)[0]
        observed["flashmla_target"] = TRITON_TARGET
        observed["flashmla_calls"] = observed.get("flashmla_calls", 0) + 1
        return output

    backend._call_flash_mla_with_kvcache = call


def validate(runner, case, options):
    from module_models.entry import describe_tensor
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    backend = runner.attn_backend
    if type(backend).__name__ not in _BACKENDS or any(
            got != "dsv4" for got in (runner.prefill_attention_backend_str,
                                     runner.decode_attention_backend_str)):
        raise NotImplementedError(f"Expected dsv4, got {type(backend).__name__}")
    pool = runner.token_to_kv_pool
    if (not isinstance(pool, DeepSeekV4TokenToKVPool) or runner.page_size != 256
            or pool.sliding_window != 128 or pool.compression_ratios != [case["native"]["compress_ratio"]]):
        raise NotImplementedError("DAS did not construct the requested one-layer V4 cache")
    if case.get("v41_config"):
        ratio = case["native"]["compress_ratio"]
        if not getattr(backend, "is_dsv41", False):
            raise NotImplementedError("DAS backend did not select the deepseek_v41 model path")
        if ratio:
            if (ratio not in backend.low_ratios or pool.source_layer_of(0) != 0
                    or pool.get_extra_key_page_size(0) != runner.page_size // ratio
                    or not pool.index_pools[ratio].use_fp4_indexer):
                raise NotImplementedError(f"V4.1 C{ratio} requires a native KV source and FP4 index pool")
    if case["phase"] in ("target_verify", "dspark"):
        draft_width = getattr(backend, "speculative_num_draft_tokens", None)
        if draft_width is None:
            draft_width = runner.server_args.speculative_num_draft_tokens
        if (not runner.spec_algorithm.is_dspark()
                or backend.is_dspark_draft != (case["phase"] == "dspark")
                or draft_width != case["draft_tokens"] + 1):
            raise NotImplementedError("DAS resolved a different DSpark role or gamma")

    # MQALayer and DSparkAttention call get_attn_backend().forward directly,
    # bypassing RadixAttention.__call__. Record only the first call per step.
    original = backend.forward
    observed = runner.model.observed
    triton_mla = case.get("flashmla_target") == TRITON_TARGET
    if triton_mla:
        _bind_hcu_triton(backend, observed, pool)

    @wraps(original)
    def observe(*args, **kwargs):
        if "attention" not in observed:
            q, k, v = (args[i] if i < len(args) else kwargs[name]
                       for i, name in enumerate(("q", "k", "v")))
            # When Q is padded the sentinel can be its unpadded view.
            placeholder = (not kwargs.get("save_kv_cache", True) and k is v and
                           (k is q or (k is not None and k.ndim == 3 and k.shape[1] > 1)))
            physical = (q, None, None) if placeholder else (q, k, v)
            observed.update(attention=[describe_tensor(x) for x in physical],
                            attention_class=type(backend).__name__, shared_kv=k is v,
                            compress_ratio=kwargs.get("compress_ratio"),
                            save_kv_cache=kwargs.get("save_kv_cache"), kv_placeholder=placeholder)
        before = observed.get("flashmla_calls", 0)
        out = original(*args, **kwargs)
        if triton_mla and observed.get("flashmla_calls", 0) == before:
            raise NotImplementedError("dsv4 bypassed triton_fp8_attention_fwd. "
                                      "For prefill use SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=0")
        return out

    backend.forward = observe


def build(cls, case, quant_config, prefix):
    native = case["native"]
    if native.get("source", {}).get("layer_stack"):
        from sglang.srt.layers.layer_boundary import get_attn_tp_context
    else:
        from sglang.srt.layers.communicator import get_attn_tp_context
    config = SimpleNamespace(**native["params"], max_position_embeddings=case["max_context"])
    args = dict(config=config, layer_id=0, quant_config=quant_config, prefix=prefix)
    if "stage_id" in native:
        args.update({k: native[k] for k in ("stage_id", "num_stages", "num_target_layers")})
    elif import_module(_MODULE)._FP8_WO_A_GEMM:
        raise NotImplementedError("BF16 dummy V4 requires SGLANG_OPT_FP8_WO_A_GEMM=0 before import")
    layer = cls(**args)
    get_attn_tp_context().init_context(config.q_lora_rank, is_dsa=True)
    return layer


def post_load_weights(layer, case):
    if "stage_id" not in case["native"]:
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        owner = SimpleNamespace(model=SimpleNamespace(layers=[layer], start_layer=0, end_layer=1),
                                vision=None, encoder_only=False, wo_a_fp8=False, modules=layer.modules)
        DeepseekV4ForCausalLM.post_load_weights(owner)


def prepare(layer, case, positions, forward_batch):
    import torch
    x = torch.randn((positions.numel(), layer.hc_mult, case["hidden_size"]),
                    dtype=torch.bfloat16, device=positions.device)
    if case.get("v41_config") and case["phase"] == "target_verify":
        from sglang.srt.environ import envs
        from sglang.srt.utils import is_hcu
        if is_hcu() and envs.SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE.get():
            forward_batch.prepare_hcu_moe_valid_token_mask(x.shape[0])
    # On HIP/HCU V4.1 consumes the preceding sublayer's mHC pre-mix.
    # The first layer and first draft stage start without a previous mix.
    if (case.get("v41_config") and case["logical_layer"] > 0
            and hasattr(layer, "forward_hc_pre_from_prev")):
        pre = torch.rand(x.shape[:2], dtype=torch.float32, device=x.device)
        return dict(hidden_states=x, prev_pre=pre)
    return dict(hidden_states=x)


def prepare_candidates(runner, batch, dirty):
    """Produce native C1 candidate metadata outside observation and timing.

    The V4.1 publishing and consuming layers have matching projection and KV
    dimensions. This one-slot benchmark reuses its dummy weights, switching
    the indexer's role according to the two original logical layer numbers.
    """
    import torch
    model = runner.model
    backend = runner.attn_backend
    indexer = model.layer.self_attn.indexer
    if not all(hasattr(indexer, field) for field in ("is_candidate_source", "uses_candidates")):
        raise NotImplementedError("V4.1 C1 replay requires a candidate-aware native indexer")
    observed = model.observed.copy()
    indexer.is_candidate_source, indexer.uses_candidates = True, False
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            runner.forward(copy(batch))
            published = getattr(backend.forward_metadata, "candidate_metadata", None)
            if published is None:
                raise NotImplementedError("DAS did not publish candidate metadata for this V4.1 C1 batch")
            # Candidate construction can use its own CUDA stream.
            torch.cuda.synchronize()
    finally:
        indexer.is_candidate_source, indexer.uses_candidates = False, True
        model.reset_inputs()
        model.observed.clear()
        model.observed.update(observed)
        for buf, indices, original in dirty:
            buf.index_copy_(0, indices, original)
    model.inputs["candidate_metadata"] = published
    model.observed["candidate_metadata"] = type(published).__name__


def invoke(layer, inputs, positions, forward_batch):
    if "candidate_metadata" in inputs:
        from sglang.srt.model_executor.forward_context import get_attn_backend
        inputs = inputs.copy()
        get_attn_backend().forward_metadata.candidate_metadata = inputs.pop("candidate_metadata")
    if hasattr(layer, "stage_id"):
        result = layer(positions=positions, forward_batch=forward_batch, **inputs)
        # NonCudaDSparkMixin returns (hidden, prev_pre). CUDA hands its
        # boundary output directly to the native residual stream's final read.
        return result[0] if isinstance(result, tuple) else result
    if (getattr(layer, "hc_pre_from_prev_sublayer", False)
            and hasattr(layer, "forward_hc_pre_from_prev")):
        from sglang.srt.models.deepseek_v4_mhc import HcState
        # This is the non-CUDA DeepseekV4Model loop's native V4.1 entry.
        state = layer.forward_hc_pre_from_prev(
            positions=positions, state=HcState(inputs["hidden_states"], inputs.get("prev_pre")),
            input_ids=forward_batch.input_ids, input_ids_global=forward_batch.input_ids,
            forward_batch=forward_batch)
        return state.materialized(layer.hc_cfg).residual
    result = layer(
        positions=positions, input_ids=forward_batch.input_ids,
        input_ids_global=forward_batch.input_ids, forward_batch=forward_batch, **inputs)
    if not isinstance(result, tuple):
        return result
    hidden, residual, post, comb = result
    # Native DeepseekV4Model finishes a deferred cross-layer HC at its boundary.
    return layer.hc_post(hidden, residual, post, comb) if residual is not None else hidden


def prepare_batch(bench, runner, case, batch, step):
    if step["prefix_lens"] != step.get("position_lens", step["prefix_lens"]):
        raise ValueError("dsv4 requires complete logical history before sparse selection")
    if case["phase"] == "dspark":
        width = batch.spec_info.draft_token_num
        if width != case["draft_tokens"]:
            raise ValueError("draft block width differs from DSpark gamma")
    elif case["phase"] == "target_verify":
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        # DAS DSparkTargetVerifier.run_non_compact uses linear DFlash metadata.
        width = case["draft_tokens"] + 1
        batch.capture_hidden_mode = CaptureHiddenMode.FULL
        batch.spec_info = DFlashVerifyInput(
            draft_token=batch.input_ids, positions=batch.positions, draft_token_num=width,
            custom_mask=None, capture_hidden_mode=batch.capture_hidden_mode,
            live_seq_lens_cpu=batch.seq_lens_cpu)
        if hasattr(runner.attn_backend, "make_forward_metadata_from_raw_verify"):
            return
    else:
        return
    # Draft and target backends without raw verify planning use the pre-write
    # device length and post-write CPU length when computing maximum context.
    if batch.seq_lens_cpu is not None:
        batch.seq_lens_cpu = batch.seq_lens_cpu + width
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())


def configure_worker(cases):
    """Resolve the HCU-only override after device detection, before installing hooks."""
    if not use_hcu_triton():
        return
    print(f"dsv4 HCU FlashMLA -> {TRITON_TARGET}", flush=True)
    for case in cases:
        # Resolve profiling independently so --no-dump can still profile the
        # actual HCU path. Keep any explicit sampling policies unchanged.
        for key in ("targets_to_capture", "profile_targets"):
            targets = case.get(key, [])
            explicit = [t for t in targets if not t.get("optional")]
            if not any(t["module"] == _TRITON_MODULE and t["function"] == _TRITON_FWD for t in explicit):
                explicit.extend(dict(t, optional=False) for t in targets
                                if t["module"] == _TRITON_MODULE and t["function"] == _TRITON_FWD)
            case[key] = explicit
        case["flashmla_target"] = TRITON_TARGET


def attention_targets(phase):
    symbols = [
        ("flash_mla", "flash_mla_with_kvcache"),
        ("sgl_kernel.flash_mla", "flash_mla_with_kvcache"),
        (_TRITON_MODULE, _TRITON_FWD),
        ("sglang.kernels.ops.attention.flash_mla_sm120", "flash_mla_with_kvcache_sm120"),
    ]
    if phase == "prefill":
        symbols.extend((m, "flash_mla_sparse_fwd") for m in (
            "flash_mla.flash_mla_interface", "flash_mla", "sgl_kernel.flash_mla"))
        symbols.append(("sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90",
                        "sparse_mla_q8kv8_prefill_fwd"))
    targets = [dict(module=m, function=f, optional=True,
                    sampling="all" if phase == "prefill" else "power_of_2") for m, f in symbols]
    for target in targets:
        if target["module"] == _TRITON_MODULE:
            # DAS uses from-imports in optimized.py, plus a fallback call in
            # fused.py. Both lookup sites refer to the same replayable function.
            target.update(trace_launches=True, host_candidates=[
                dict(module=_FUSED, function=name, aliases=[_OPTIMIZED]) for name in _LAUNCHERS])
    return targets
