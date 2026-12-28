"""Single-layer GLM DSA adapter. No device imports on the generator."""

import ast
from contextlib import ExitStack, contextmanager
from functools import wraps
from importlib import import_module
from types import SimpleNamespace


ARCH = "GlmMoeDsaForCausalLM"
HCU_FLASH = "flash_mla.flash_mla_interface"
CUDA_FLASH = "sgl_kernel.flash_mla"
PAGE = 64
DSA_FIELDS = ("dsa_prefill_backend", "dsa_decode_backend")
_HIP_RAW = {"triton", "tilelang", "aiter"}
_FLASH = {"flashmla_auto", "flashmla_kv", "flashmla_sparse", "flashmla_sparse_q8"}
_OPS = "sglang.kernels.ops.attention."


def dsa_choices(tree):
    """Read both DSA Arg declarations as data, without importing SGLang."""
    module = "sglang.srt.arg_groups.fields.exec_"
    try:
        src = tree.read_file(module)
    except ValueError:  # DAS before the ServerArgs field split
        module = "sglang.srt.server_args"
        src = tree.read_file(module)
    root = ast.parse(src, filename=module)
    constants = {t.id: n.value for n in root.body if isinstance(n, ast.Assign)
                 for t in n.targets if isinstance(t, ast.Name)}
    result = {}
    for node in ast.walk(root):
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        field = node.target.id
        if field not in DSA_FIELDS:
            continue
        for kw in ast.walk(node.annotation):
            if not isinstance(kw, ast.keyword) or kw.arg != "choices":
                continue
            value = kw.value
            if isinstance(value, ast.Name):
                value = constants.get(value.id, value)
            names = ast.literal_eval(value)
            if (not isinstance(names, (list, tuple)) or not names
                    or not all(isinstance(v, str) and v for v in names) or field in result):
                raise ValueError(f"Invalid {field} choices in {module}")
            result[field] = list(names)
    if len(result) != len(DSA_FIELDS):
        raise ValueError(f"Cannot identify both DSA backend declarations in {module}")
    return result


def check_source_choices(tree, case, *, choices=None):
    """Validate explicit overrides against the deployed build before device imports."""
    requested = {k: case[k] for k in DSA_FIELDS if case.get(k) is not None}
    if not requested:
        return
    try:
        if choices is None:
            choices = dsa_choices(tree)
    except (ValueError, SyntaxError) as exc:
        raise NotImplementedError(f"Cannot verify installed SGLang DSA options: {exc}") from exc
    missing = {k: v for k, v in requested.items() if v not in choices[k]}
    if not missing:
        return
    details = [f"--{k.replace('_', '-')} {v} (available: {', '.join(choices[k])})"
               for k, v in missing.items()]
    if missing.get("dsa_decode_backend") == "triton":
        details.append("This build lacks a selectable Triton DSA decode backend. "
                       "A Triton prefill kernel alone cannot provide decode.")
    origin = "Installed SGLang" if tree else "The SGLang source used for generation"
    raise NotImplementedError(
        f"{origin} does not support the requested DSA options:\n" + "\n".join(details)
        + "\nUse a SGLang build supporting these options or omit the overrides for native defaults.")


def resolve(case):
    if case.get("page_size") is None:
        case.update(page_size=PAGE, page_size_source="DAS DSA FP8")
    reason = "GLM-5.1 requires dsa for the native indexer's topk_indices"
    if case.get("variant") == "glm_5_3":
        reason = "GLM-5.3 requires DSA sparse attention with computed or carried indices"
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


def configure_sizes(case, native, spec):
    """Map one source block to cache slot zero, retaining the next layer's sharing decision."""
    draft = case["module"] == "nextn_moe_layer"
    moe = case["module"] != "dense_layers"
    share = case["module"] == "moe_layers_reuse"
    reuse = share or case["phase"] == "draft_decode"
    if (draft != (case["source_stage"] in ("P′", "D", "E"))
            or reuse != (case["index_strategy"] == "reuse")
            or (case["head_dim"], case["v_dim"], case["kv_heads"]) != (576, 512, 1)
            or (case["dtype"], case["kv_dtype"]) != ("bfloat16", "fp8_e4m3")
            or case["kv_len"] != case["index_topk"] or case["kv_slot_bytes"] != 656
            or case["page_size"] != PAGE or not spec["mla"]):
        raise ValueError("inconsistent GLM-5.3 sparse layer role, precision or layout")
    if (moe and (not 0 < spec["top_k"] <= spec["experts"] or not spec["intermediate"]
                 or spec["shared"] != spec["intermediate"])) or (not moe and not spec["dense"]):
        raise ValueError("inconsistent GLM-5.3 expert or dense layer widths")
    # The actual NextN layer always owns an indexer. Passing a carry is what
    # distinguishes its draft decode from its prefill and refill forwards.
    pattern = "SS" if share else "FS" if moe and not draft else "FF"
    native.update(source_layer_id=case["logical_layer"], index_strategy=case["index_strategy"])
    conf = native["params"]
    conf.update(architectures=[ARCH + ("NextN" if draft else "")],
                first_k_dense_replace=int(not moe), intermediate_size=spec["dense"],
                moe_intermediate_size=spec["intermediate"], num_experts_per_tok=spec["top_k"],
                q_lora_rank=spec["q_rank"], kv_lora_rank=case["v_dim"],
                qk_nope_head_dim=spec["nonrope"], qk_rope_head_dim=spec["rope"],
                head_dim=spec["nonrope"] + spec["rope"], v_head_dim=spec["o_width"],
                n_routed_experts=spec["experts"] or None, n_shared_experts=int(moe),
                moe_layer_freq=1, num_hash_layers=0, norm_topk_prob=True, n_group=1,
                topk_group=1, topk_method="noaux_tc", scoring_func="sigmoid", routed_scaling_factor=1.0,
                index_head_dim=case["index_dim"], index_n_heads=case["index_heads"],
                index_topk=case["index_topk"], index_topk_freq=1, index_topk_pattern=pattern)
    if not share:
        heads, dim = conf["index_n_heads"], conf["index_head_dim"]
        native["extra_weight_elements"] = spec["q_rank"] * heads * dim + case["hidden_size"] * (heads + dim)
    notes = native["assumptions"]
    notes.append("GLM-5.3 Block FP8 workbook. Local BF16 dummy projections, FP8 KV and synthetic history. "
                 "No TP/DP gather or DeepEP exchange.")
    if draft:
        notes.append("NextN starts at the native decoder after the embedding/hidden eh_proj fusion.")
    if moe:
        notes.append("EP1 dummy routing across the full expert set. Per-expert loads are not replayed.")
    if reuse:
        notes.append("Synthetic causal top-k from a preceding layer or MTP step. No MQA recomputation.")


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
    options["page_size"] = PAGE
    # Omission is significant: DAS checks whether *both* fields are unset
    # before choosing HCU defaults. Never copy those defaults into ServerArgs.
    for name in DSA_FIELDS:
        if case.get(name) is not None:
            options[name] = case[name]


def _raw_kv(backends):
    return bool(backends & (_HIP_RAW | {"trtllm"}))


def _check_layout(prefill, decode):
    backends = {prefill, decode}
    if decode in ("flashmla_auto", "flashmla_sparse_q8"):
        raise NotImplementedError(f"{decode} has no DSA decode dispatch in this DAS build")
    if _raw_kv(backends) and backends & _FLASH:
        # In _forward_flashmla_kv the fallback quantize_k_cache asserts BF16.
        # A raw 576-byte FP8 pool cannot be converted through that path.
        raise NotImplementedError(
            f"DSA {prefill},{decode} mixes raw FP8 KV (576 bytes) with a FlashMLA "
            "consumer requiring scaled KV (656 bytes). On HCU try dsa triton,triton.")


def check_resolved(cfg, options):
    """Check the *resolved* pair before load, including partially specified pairs."""
    for name in DSA_FIELDS:
        value = getattr(cfg, name)
        if not value or (name in options and value != options[name]):
            raise NotImplementedError(
                f"DAS resolved {name}={value!r}, requested {options.get(name)!r}")
    _check_layout(cfg.dsa_prefill_backend, cfg.dsa_decode_backend)


def metadata(runner, options):
    b = runner.attn_backend
    prefill = ("flashmla_auto" if getattr(b, "enable_auto_select_prefill_impl", False)
               else b.dsa_prefill_impl)
    return dict(dsa_prefill_backend=prefill, dsa_decode_backend=b.dsa_decode_impl,
                dsa_options={k: options[k] for k in DSA_FIELDS if k in options},
                dsa_kv_cache_dim=runner.token_to_kv_pool.kv_cache_dim)


def validate(runner, case, options):
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    b, pool = runner.attn_backend, runner.token_to_kv_pool
    p = case["native"]["params"]
    resolved = metadata(runner, options)
    for name, value in resolved["dsa_options"].items():
        if resolved[name] != value:
            raise NotImplementedError(f"DSA backend initialized {name}={resolved[name]}, requested {value}")
    raw = _raw_kv({b.dsa_prefill_impl, b.dsa_decode_impl})
    dim = 576 if raw else 656
    shared = case.get("variant") == "glm_5_3" and case["module"] == "moe_layers_reuse"
    index_layers = ((), (0,)) if shared else ((0,),)
    if (not isinstance(pool, DSATokenToKVPool) or bool(pool.dsa_kv_cache_store_fp8) == raw
            or pool.kv_cache_dim != dim or pool.page_size != PAGE
            or pool.index_head_dim != p["index_head_dim"] or pool.indexer_layer_ids not in index_layers):
        raise NotImplementedError(f"Expected single-layer DSA FP8 cache ({dim} B/row) and index-K pages")
    if (not b.use_dsa or b.dsa_index_topk != p["index_topk"]
            or b.num_q_heads != p["num_attention_heads"] or b.token_to_kv_pool is not pool
            or (runner.model.layer.self_attn.indexer is None) != shared):
        raise RuntimeError("DAS did not initialize the requested DSA indexer")
    if case.get("variant") == "glm_5_3":
        attn = runner.model.layer.self_attn
        if bool(attn.is_nextn) != (case["module"] == "nextn_moe_layer"):
            raise NotImplementedError("Native decoder did not preserve the requested GLM NextN role")
        if (bool(runner.model.layer.is_layer_sparse) != (case["module"] != "dense_layers")
                or (case["index_strategy"] == "reuse" and not attn.skip_topk)):
            raise NotImplementedError("GLM layer does not support the requested FFN or top-k branch")
    width = options.get("speculative_num_draft_tokens")
    if width and (b.topk != 1 or b.speculative_num_draft_tokens != width):
        raise RuntimeError("DSA lost the requested top-k 1 speculative width")


def cache_bytes(case, capacity):
    # FP8 latent + per-128 FP32 scales + BF16 rotary. Reserve the largest
    # native index-K mode (gfx936 INT8 + BF16 dequant workspace + page flags).
    latent, rope = case["v_dim"], case["head_dim"] - case["v_dim"]
    raw = _raw_kv({case.get(k) for k in DSA_FIELDS})
    row = latent + rope if raw else latent + 4 * (latent // 128) + 2 * rope
    return capacity * (row + 132 + 256) + 4 * ((capacity + PAGE - 1) // PAGE)


def _stores(pool):
    if getattr(pool, "indexer_layer_ids", None) == ():
        return pool.kv_buffer[0], None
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
            if attn.indexer is not None:
                key = random_input(1, pool.index_head_dim) if hcu else random_input(pool.index_head_dim)
                attn.indexer._store_index_k_cache(forward_batch=SimpleNamespace(out_cache_loc=loc),
                                                  layer_id=0, key=key,
                                                  out_cache_loc=loc, act_quant=act_quant)
    layout = "packed_mla" if pool.dsa_kv_cache_store_fp8 else "raw_mla"
    return [dict(name=name, shape=list(buf.shape), stride=list(buf.stride()),
                 dtype=str(buf.dtype), shared=False)
            for name, buf in ((layout, kv), ("index_k", index)) if buf is not None]


def snapshot(torch, runner, locations):
    kv, index = _stores(runner.token_to_kv_pool)
    saved = []
    for buf, ids in ((kv, locations), (index, torch.unique(locations // PAGE))):
        if buf is None:
            continue
        target = buf.view(torch.uint8) if buf.element_size() == 1 else buf
        saved.append((target, ids, target.index_select(0, ids)))
    return saved


def prepare_batch(bench, runner, case, batch, step):
    """Build the index handoff using the current request table, outside timing."""
    if case["index_strategy"] != "reuse":
        return
    import inspect

    torch, backend = bench.torch, runner.attn_backend
    layer = runner.model.layer
    if ("prev_topk_indices" not in inspect.signature(layer.forward).parameters
            or not hasattr(layer.self_attn, "should_run_indexer")
            or not hasattr(backend, "use_fused_topk")):
        raise NotImplementedError("DSA reuse requires a native prev_topk_indices input and indexer gate")
    draft = case["phase"] == "draft_decode"
    width, device = case["index_topk"], batch.input_ids.device
    # Each packed row sees its own causal prefix. All draft substeps reuse
    # the same seed from the prior refill, before any new draft token.
    visible, requests, offsets = [], [], []
    offset = 0
    for i, (prefix, count) in enumerate(zip(step["prefix_lens"], step["query_lens"])):
        visible.extend([prefix - step["substep"]] if draft else range(prefix + 1, prefix + count + 1))
        requests.extend([i] * count)
        offsets.extend([offset] * count)
        offset += prefix + count
    if not visible or min(visible) < width or len(visible) != batch.input_ids.numel():
        raise NotImplementedError("DSA carry has insufficient valid history for the worksheet index width")
    # One index in each disjoint band. Preserve the sorted, distinct order and
    # keep memory O(query rows * top-k), independent of prompt length.
    def column(values):
        return torch.tensor(values, device=device, dtype=torch.int32)[:, None]

    rng = torch.Generator(device=device).manual_seed(torch.initial_seed() - step["substep"])
    jitter = torch.randint(width, (len(visible), 1), device=device, dtype=torch.int32, generator=rng)
    cols = torch.arange(width, device=device, dtype=torch.int32)
    indices = (column(visible) * cols + jitter) // width
    layout = "request_local"
    if backend.use_fused_topk:
        # The backend can resolve flashmla_auto to a ragged prefill. Ask the
        # real selector for this batch before deriving the index representation.
        if case["phase"] == "prefill":
            backend.set_dsa_prefill_impl(batch)
        method = backend.get_topk_transform_method(batch.forward_mode).name
        if method == "RAGGED" and case["phase"] == "prefill":
            indices = indices + column(offsets)
            layout = "packed_offsets"
        elif method == "PAGED":
            req = batch.req_pool_indices[column(requests).long()]
            indices = runner.req_to_token_pool.req_to_token[req, indices.long()].to(torch.int32)
            layout = "physical_slots"
        else:
            raise NotImplementedError(f"Unsupported DSA fused index layout: {method}")
    if layer.self_attn.should_run_indexer(indices):
        raise NotImplementedError("Installed DSA layer recomputes MQA for a carried top-k")
    if draft:
        if not hasattr(batch.spec_info, "dsa_topk_indices"):
            raise NotImplementedError("EagleDraftInput does not accept the DSA NextN index carry")
        batch.reuse_dsa_topk_indices = True
        batch.spec_info.dsa_topk_indices = indices
    else:
        batch.xlsx_prev_topk_indices = indices
    batch.xlsx_index_layout = layout


def carried_indices(case, batch):
    if case["phase"] != "draft_decode":
        return batch.xlsx_prev_topk_indices
    try:
        from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
        indices = IndexTopKShareState.from_mtp_carry(batch).topk_indices
    except (ImportError, AttributeError) as exc:
        raise NotImplementedError("Missing native DSA NextN index carry interface") from exc
    if indices is None:
        raise NotImplementedError("DSA NextN could not recover the supplied top-k seed")
    return indices


def _stage(phase):
    # TARGET_VERIFY and DRAFT_EXTEND_V2 enter forward_extend, but the
    # implementation is selected from the *decode* option in both cases.
    return "prefill" if phase == "prefill" else "decode"


def _triton_entry(phase):
    if phase in ("decode", "draft_decode"):
        return _OPS + "dsa.triton_sparse_mla_decode", "triton_sparse_mla_decode_splitk"
    return _OPS + "dsa.triton_sparse_mla", "triton_sparse_mla_fwd"


_OTHER_ENTRIES = {
    "triton_sparse_mla": (_OPS + "dsa.triton_sparse_mla_prefill", "sparse_mla_prefill"),
    "tilelang": (_OPS + "dsa.tilelang_kernel", "tilelang_sparse_fwd"),
    "flashmla_sparse_q8": (_OPS + "sparse_mla_q8kv8_prefill_sm90", "sparse_mla_q8kv8_prefill_fwd"),
    "flashinfer_sparse_mla": (_OPS + "flash_mla_sm120", "flashinfer_sparse_mla_forward"),
    "trtllm": ("flashinfer.decode", "trtllm_batch_decode_with_kv_cache_mla"),
    "aiter": ("sglang.srt.layers.attention.dsa_backend", "mla_decode_fwd"),
    "fa3": ("sglang.srt.layers.attention.dsa_backend", "flash_attn_with_kvcache"),
}


def attention_targets(phase, case=None):
    """Candidates only. Leave omitted ServerArgs unresolved on the host."""
    stage = _stage(phase)
    selected = (case or {}).get(f"dsa_{stage}_backend")
    sampling = "all" if stage == "prefill" else "power_of_2"

    def target(module, function, **extra):
        return dict(module=module, function=function, sampling=sampling, optional=True, **extra)

    if selected == "triton":
        module, function = _triton_entry(phase)
        return [target(module, function, trace_launches=True,
                       host_candidates=[dict(module=module, function=function)])]
    if selected in _OTHER_ENTRIES:
        return [target(*_OTHER_ENTRIES[selected], trace_launches=selected == "triton_sparse_mla")]

    # get_flashmla_op looks these up on every dispatch. HCU can take the
    # raw pybind path when the sparse indices have already been sorted.
    targets = []
    if selected in (None, "flashmla_auto", "flashmla_kv"):
        targets.extend(target(m, "flash_mla_with_kvcache") for m in (HCU_FLASH, CUDA_FLASH))
    if selected in ("flashmla_sparse", "flashmla_auto") or (selected is None and stage == "prefill"):
        targets.extend(target(m, "flash_mla_sparse_fwd") for m in (HCU_FLASH, CUDA_FLASH))
        targets.append(target(HCU_FLASH, "sparse_prefill_fwd", owner="flash_mla_cuda"))
    return targets


def preflight(case=None):
    """Check requested providers without forcing a FlashMLA import for Triton."""
    from sglang.srt.utils import is_cuda, is_hcu

    case = case or {}
    prefill, decode = (case.get(k) for k in DSA_FIELDS)
    backends = {prefill, decode}
    hcu, cuda = is_hcu(), is_cuda()
    if not hcu and not cuda:
        from sglang.srt.utils import is_hip
        if not is_hip():
            raise NotImplementedError("DAS GLM DSA requires CUDA or ROCm/HIP")
    if prefill == "triton_sparse_mla":
        if not cuda or case["q_heads"] > 32:
            raise NotImplementedError(
                "triton_sparse_mla requires CUDA SM90+ and at most 32 Q heads. "
                "On HCU use dsa triton,triton.")
        import torch
        if torch.cuda.get_device_capability()[0] < 9:
            raise NotImplementedError("triton_sparse_mla requires CUDA SM90+")
    if "triton" in backends and cuda:
        raise NotImplementedError("DSA triton requires ROCm/HIP")
    _check_layout(prefill, decode)

    try:
        if hcu:
            from lightop import attention
            getattr(attention, "fuse_layernorm_rotary_embedding")
            if not _raw_kv(backends):
                from lightop import kvcache
                getattr(kvcache, "fused_quantize_and_store_mla_kv_cache")
        elif cuda:
            import_module("deep_gemm")
        if backends & {"flashmla_auto", "flashmla_kv", "flashmla_sparse"} or (hcu and backends == {None}):
            flash = import_module(HCU_FLASH if hcu else CUDA_FLASH)
            required = []
            if backends & {"flashmla_kv", "flashmla_auto"} or backends == {None}:
                required.extend(("get_mla_metadata", "flash_mla_with_kvcache"))
            if backends & {"flashmla_sparse", "flashmla_auto"} or backends == {None}:
                required.append("flash_mla_sparse_fwd")
            for name in required:
                if not callable(getattr(flash, name)):
                    raise NotImplementedError(f"Missing FlashMLA function {name}")
        phase = case.get("phase", "prefill")
        selected = case.get(f"dsa_{_stage(phase)}_backend")
        if selected == "triton" or selected in _OTHER_ENTRIES:
            for target in attention_targets(phase, case):
                if not callable(getattr(import_module(target["module"]), target["function"])):
                    raise NotImplementedError(f"Missing DSA entry {target['function']}")
    except (ImportError, AttributeError, OSError) as exc:
        raise NotImplementedError(f"GLM DSA dependency unavailable: {exc}") from exc


def _api_inputs(name, args, kwargs):
    # All DAS FlashMLA and Triton calls pass named tensors except the sorted
    # pybind fast path and sparse_mla_prefill, which both take (q, kv, idx).
    if name in ("sparse_prefill_fwd", "sparse_mla_prefill"):
        positional = ("q", "kv", "indices")
    else:
        positional = ()
    arguments = {positional[i] if i < len(positional) else f"arg{i}": x for i, x in enumerate(args)}
    arguments.update(kwargs)
    return dict(entry=name, inputs={
        key: dict(shape=list(t.shape), dtype=str(t.dtype), stride=list(t.stride()))
        for key, t in arguments.items() if hasattr(t, "shape") and callable(getattr(t, "stride", None))
    })


def _check_size_api(case, api):
    """Reconcile the worksheet FlashMLA KV contract with the actual kernel API."""
    entry, tensors = api["entry"], api["inputs"]
    q, pool, idx, lengths = case["logical_shapes"]
    r, _, h, d = q
    v = case["v_dim"]
    bf16, int32 = {"torch.bfloat16"}, {"torch.int32"}
    fp8 = {"torch.float8_e4m3fn", "torch.float8_e4m3fnuz"}

    def check(name, shape, dtypes):
        t = tensors.get(name) or {}
        actual = t.get("shape", [])
        if (len(actual) != len(shape) or any(got < 1 or (want is not None and got != want)
                                             for got, want in zip(actual, shape))
                or t.get("dtype") not in dtypes or t.get("stride", [0])[-1] != 1):
            raise NotImplementedError(f"GLM {entry} {name}: expected {shape}, {sorted(dtypes)}, "
                                      f"unit last stride, observed {t}")

    if entry == "flash_mla_with_kvcache":
        check("q", q, bf16)
        check("k_cache", [None, *pool[1:]], fp8 | {"torch.uint8"})
        check("cache_seqlens", lengths, int32)
        api.update(layout="paged_656", source_pages=pool[0],
                   runtime_pages=tensors["k_cache"]["shape"][0])
    elif entry in ("triton_sparse_mla_fwd", "triton_sparse_mla_decode_splitk"):
        check("q_nope", [r, h, v], bf16 | fp8)
        check("q_rope", [r, h, d - v], {tensors["q_nope"]["dtype"]})
        check("kv", [None, 1, d], fp8)
        api.update(layout="split_query_raw_576", source_slot_bytes=pool[-1])
    elif entry in ("flash_mla_sparse_fwd", "sparse_prefill_fwd", "sparse_mla_prefill"):
        check("q", [r, h, d], bf16)
        check("kv", [None, 1, d], bf16)
        if entry == "sparse_mla_prefill":
            idx = [r, idx[-1]]
        api.update(layout="ragged_dequantized_bf16", source_slot_bytes=pool[-1])
    else:
        raise NotImplementedError(f"Cannot verify GLM-5.3 DSA input layout for {entry}")
    check("indices", idx, int32)


@contextmanager
def observe(runner, case, resolved):
    """Witness successful calls through the already installed capture hooks."""
    observed = runner.model.observed

    def wrap(fn, name):
        @wraps(fn)
        def witness(*args, **kwargs):
            previous = observed.get("dsa_calls", 0)
            out = fn(*args, **kwargs)
            # The Python FlashMLA API may itself invoke the registered pybind
            # function. Count that as one call and retain the inner entry.
            if observed.get("dsa_calls", 0) == previous:
                observed["dsa_entry"] = name
                observed["dsa_calls"] = previous + 1
                if case.get("format") == "sizes" and "dsa_api" not in observed:
                    observed["dsa_api"] = _api_inputs(name, args, kwargs)
            return out
        return witness

    with ExitStack() as stack:
        if case.get("variant") == "glm_5_3":
            indexer = runner.model.layer.self_attn.indexer
            if indexer is not None:
                def count_indexer(module, inputs):
                    observed["_indexer_calls"] = observed.get("_indexer_calls", 0) + 1
                stack.callback(indexer.register_forward_pre_hook(count_indexer).remove)
        for target in attention_targets(case["phase"], resolved):
            module, name = target["module"], target["function"]
            if module in (HCU_FLASH, CUDA_FLASH):
                from sglang.srt.utils import is_hcu
                if (module == HCU_FLASH) != is_hcu():
                    continue
            owner = import_module(module)
            if target.get("owner"):
                owner = getattr(owner, target["owner"], None)
            original = getattr(owner, name, None)
            if not callable(original):
                continue  # optional sorted-index pybind entry
            setattr(owner, name, wrap(original, name))
            stack.callback(setattr, owner, name, original)
        yield


def check_dispatch(runner, case, batch):
    """Check the actual endpoint, including the dynamic FlashMLA prefill choice."""
    observed = runner.model.observed
    mode = batch.forward_mode.name
    stage = "prefill" if mode == "EXTEND" else "decode"
    b = runner.attn_backend
    impl = "dense_mha" if b.use_mha else getattr(b, f"dsa_{stage}_impl")
    observed.update(dsa_stage=stage, dsa_impl=impl)
    requested = case.get(f"dsa_{stage}_backend")
    if requested and requested not in (impl, "flashmla_auto"):
        raise NotImplementedError(f"Requested DSA {stage}={requested}, observed {impl} for {mode}")
    entry = observed.get("dsa_entry")
    if not entry:
        raise NotImplementedError(f"No verified DSA entry for {mode}, observed implementation {impl}")
    if case.get("variant") == "glm_5_3":
        api = observed.get("dsa_api", {})
        if api.get("entry") != entry:
            raise NotImplementedError(f"Missing or changed GLM attention API for {entry}")
        if "layout" not in api:
            _check_size_api(case, api)
        calls = observed.pop("_indexer_calls", 0)
        recompute = case["index_strategy"] == "recompute"
        if bool(calls) != recompute:
            raise NotImplementedError(f"Expected GLM {case['index_strategy']}, saw {calls} MQA calls")
        idx = observed.get("topk_indices") or {}
        if (idx.get("shape") != [batch.input_ids.numel(), case["index_topk"]]
                or idx.get("dtype") != "torch.int32"):
            raise NotImplementedError(f"Cannot confirm the GLM sparse index input: {idx}")
        observed.update(index_strategy=case["index_strategy"], indexer_calls=calls,
                        index_layout=getattr(batch, "xlsx_index_layout", "native"),
                        logical_layer=case["logical_layer"], cache_slot=0)
    if impl == "triton" and entry != _triton_entry(case["phase"])[1]:
        raise NotImplementedError(f"Unexpected DSA Triton entry {entry} for {mode}")
    if ((impl == "flashmla_kv" and entry != "flash_mla_with_kvcache")
            or (impl == "flashmla_sparse" and entry not in ("flash_mla_sparse_fwd", "sparse_prefill_fwd"))):
        raise NotImplementedError(f"Unexpected DSA {impl} entry {entry} for {mode}")


def sparse_prefill_adapter(fn):
    """Expose the positional pybind ABI in dsa_backend._forward_flashmla_sparse."""
    def sparse_prefill_fwd(q, kv, indices, sm_scale, d_v, attn_sink=None, topk_length=None):
        return fn(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
    return sparse_prefill_fwd
