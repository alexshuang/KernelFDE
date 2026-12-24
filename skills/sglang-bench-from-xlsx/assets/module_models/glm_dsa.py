"""GLM-5.1 sparse MLA, DAS a031c979a4. No device imports on the generator."""

from contextlib import contextmanager
from importlib import import_module


ARCH = "GlmMoeDsaForCausalLM"
HCU_FLASH = "flash_mla.flash_mla_interface"
CUDA_FLASH = "sgl_kernel.flash_mla"
PAGE = 64


def resolve(case):
    if case.get("page_size") is None:
        case.update(page_size=PAGE, page_size_source="DAS DSA FP8")
    reason = "GLM-5.1 requires dsa for the native indexer's topk_indices"
    return dict(module="sglang.srt.models.deepseek_v2", class_name="DeepseekV2DecoderLayer",
                parent_module="sglang.srt.models.glm4_moe",
                blocked_backends={"triton": reason, "fa3": reason})


def configure(case, native, ops):
    """Complete the common DeepSeek layer configuration from the indexer rows."""
    if case["op_name"] not in ("sparse_mla_prefill", "sparse_mla_decode"):
        raise ValueError("expected a GLM sparse MLA row")
    if case["kv_dtype"] != "fp8_e4m3" or case["dtype"] != "bfloat16":
        raise ValueError("GLM DSA adapter requires BF16 activations and FP8 E4M3 KV")
    p = native["params"]
    hidden = p["hidden_size"]
    q_rank, q_width = ops["indexer_wq_b"]["input_shapes"][1]
    k_input, dim = ops["indexer_wk"]["input_shapes"][1]
    gate_input, heads = ops["indexers_proj"]["input_shapes"][1]
    if (k_input != hidden or gate_input != hidden or q_rank != p["q_lora_rank"]
            or dim != 128 or heads < 1 or heads * dim != q_width):
        raise ValueError("inconsistent indexer projection dimensions")
    widths = {op["output_shapes"][0][-1] for name, op in ops.items()
              if name == "indexer_topk" or name.startswith("indexer_topk_slice")}
    # The K dimension of the sparse operator is the selected width. The
    # history used by the allocator comes from the *input* to indexer_topk.
    inputs = ops[case["op_name"]]["input_shapes"]
    if (widths != {2048} or len(inputs) != 4
            or any(shape[-2] != 2048 for shape in inputs[2:4])):
        raise ValueError("GLM sparse MLA requires matching 2048-wide indexer_topk and selected KV")
    if (p["kv_lora_rank"], p["qk_rope_head_dim"]) != (512, 64):
        raise ValueError("FlashMLA DSA requires latent width 512 and rotary width 64")
    draft = case["module"] == "nextn_moe_layer"
    p.update(architectures=[ARCH + ("NextN" if draft else "")],
             head_dim=p["qk_nope_head_dim"] + p["qk_rope_head_dim"],
             index_head_dim=dim, index_n_heads=heads, index_topk=2048, index_topk_freq=1)
    native["extra_weight_elements"] = (native.get("extra_weight_elements", 0)
                                       + q_rank * q_width + hidden * (dim + heads))
    native["assumptions"].append(
        "Local DSA runs a full native indexer with synthetic MLA and index-K history. "
        "The 2048 selected positions do not limit the history. CP/DP collectives are omitted.")
    if draft:
        native["assumptions"].append(
            "DeepseekV3ForCausalLMNextN decoder after fusion, with no prior shared top-k.")


def model_config(case):
    # Keep the base serving architecture on the runner (one target worker)
    # so ModelConfig derives real DSA/KV metadata. The native decoder itself
    # receives the role-specific architecture and is_nextn flag in other.build.
    return dict(case["native"]["params"], architectures=[ARCH])


@contextmanager
def registration(case, registry, entry_cls):
    """Redirect only model construction inside the isolated one-batch load."""
    if case["family"] != "glm":
        yield
        return
    original = registry.models.get(ARCH)
    if original is None:
        raise NotImplementedError(f"Missing {ARCH} in the DAS model registry")
    try:
        registry.models[ARCH] = entry_cls
        if registry.resolve_model_cls([ARCH])[0] is not entry_cls:
            raise RuntimeError("DAS did not resolve the one-layer GLM wrapper")
        yield
    finally:
        registry.models[ARCH] = original


def options(case, options):
    if case.get("page_size") != PAGE or options["attention_backend"] != "dsa":
        raise ValueError("GLM sparse MLA requires dsa with page size 64")
    # DAS FP8 HCU defaults. Auto chooses the native sparse/packed path per
    # prefill, while target verification and draft extend use decode_impl.
    options.update(page_size=PAGE, dsa_prefill_backend="flashmla_auto",
                   dsa_decode_backend="flashmla_kv")


def validate(runner, case, options):
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    b, pool = runner.attn_backend, runner.token_to_kv_pool
    p = case["native"]["params"]
    if (not isinstance(pool, DSATokenToKVPool) or not pool.dsa_kv_cache_store_fp8
            or pool.kv_cache_dim != 656 or pool.page_size != PAGE
            or pool.index_head_dim != p["index_head_dim"] or pool.indexer_layer_ids != (0,)):
        raise NotImplementedError("Expected single-layer DSA FP8 cache and index-K pages")
    if (not b.use_dsa or b.dsa_index_topk != p["index_topk"]
            or b.num_q_heads != p["num_attention_heads"] or b.token_to_kv_pool is not pool
            or not b.enable_auto_select_prefill_impl or b.dsa_decode_impl != "flashmla_kv"
            or runner.model.layer.self_attn.indexer is None):
        raise RuntimeError("DAS did not initialize the requested DSA indexer and FlashMLA path")
    width = options.get("speculative_num_draft_tokens")
    if width and (b.topk != 1 or b.speculative_num_draft_tokens != width):
        raise RuntimeError("DSA lost the requested top-k 1 speculative width")


def cache_bytes(case, capacity):
    # FP8 latent + per-128 FP32 scales + BF16 rotary. Reserve the largest
    # native index-K mode (gfx936 INT8 + BF16 dequant workspace + page flags).
    latent, rope = case["v_dim"], case["head_dim"] - case["v_dim"]
    packed = latent + 4 * (latent // 128) + 2 * rope
    return capacity * (packed + 132 + 256) + 4 * ((capacity + PAGE - 1) // PAGE)


def _stores(pool):
    index = (pool.get_index_k_with_scale_buffer(0) if pool.use_scaled_index_k_cache
             else pool.get_index_k_buffer(0))
    return pool.kv_buffer[0], index


def init_cache(torch, runner):
    """Use the very same two writers as forward, preserving scales and padding."""
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.utils import is_hcu

    pool, attn = runner.token_to_kv_pool, runner.model.layer.self_attn
    kv, index = _stores(pool)
    hcu = is_hcu()
    act_quant = None
    if not hcu:
        from sglang.kernels.ops.attention.dsa.triton_kernel import act_quant

    # The indexer resolves its pool from the context usually installed by
    # ModelRunner.forward. No model execution is required to seed its history.
    with forward_context(ForwardContext(attn_backend=runner.attn_backend)):
        for start in range(pool.page_size, kv.shape[0], 4096):
            end = min(start + 4096, kv.shape[0])
            loc = torch.arange(start, end, device=kv.device, dtype=torch.int64)

            def random_input(*dims):
                return torch.randn((end - start, *dims), device=kv.device, dtype=torch.bfloat16)

            pool.set_mla_kv_buffer(attn.attn_mqa, loc, random_input(1, pool.kv_lora_rank),
                                   random_input(1, pool.qk_rope_head_dim))
            key = random_input(1, pool.index_head_dim) if hcu else random_input(pool.index_head_dim)
            attn.indexer._store_index_k_cache(forward_batch=None, layer_id=0, key=key,
                                              out_cache_loc=loc, act_quant=act_quant)
    return [dict(name=name, shape=list(buf.shape), stride=list(buf.stride()),
                 dtype=str(buf.dtype), shared=False)
            for name, buf in (("packed_mla", kv), ("index_k", index))]


def snapshot(torch, runner, locations):
    kv, index = _stores(runner.token_to_kv_pool)
    saved = []
    for buf, ids in ((kv, locations), (index, torch.unique(locations // PAGE))):
        target = buf.view(torch.uint8) if buf.element_size() == 1 else buf
        saved.append((target, ids, target.index_select(0, ids)))
    return saved


def preflight():
    from sglang.srt.utils import is_cuda, is_hcu

    try:
        if is_hcu():
            from lightop import attention, kvcache

            getattr(attention, "fuse_layernorm_rotary_embedding")
            getattr(kvcache, "fused_quantize_and_store_mla_kv_cache")
            flash = import_module(HCU_FLASH)
        elif is_cuda():
            import_module("deep_gemm")
            flash = import_module(CUDA_FLASH)
        else:
            raise NotImplementedError("DAS GLM FlashMLA requires HCU or CUDA")
        for name in ("get_mla_metadata", "flash_mla_sparse_fwd", "flash_mla_with_kvcache"):
            if not callable(getattr(flash, name)):
                raise NotImplementedError(f"Missing FlashMLA function {name}")
    except (ImportError, AttributeError, OSError) as exc:
        raise NotImplementedError(f"GLM DSA dependency unavailable: {exc}") from exc


def attention_targets(phase):
    # get_flashmla_op looks these up on every dispatch. HCU can take the
    # raw pybind path when the sparse indices have already been sorted.
    prefill = phase == "prefill"
    targets = []
    for module in (HCU_FLASH, CUDA_FLASH):
        targets.append(dict(module=module, function="flash_mla_with_kvcache",
                            sampling="all" if prefill else "power_of_2", optional=True))
        if prefill:
            targets.append(dict(module=module, function="flash_mla_sparse_fwd",
                                sampling="all", optional=True))
    if prefill:
        targets.append(dict(module=HCU_FLASH, owner="flash_mla_cuda", function="sparse_prefill_fwd",
                            sampling="all", optional=True))
    return targets


def sparse_prefill_adapter(fn):
    """Expose the positional pybind ABI in dsa_backend._forward_flashmla_sparse."""
    def sparse_prefill_fwd(q, kv, indices, sm_scale, d_v, attn_sink=None, topk_length=None):
        return fn(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
    return sparse_prefill_fwd
