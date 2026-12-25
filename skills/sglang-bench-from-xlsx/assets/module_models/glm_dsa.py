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
    if (not isinstance(pool, DSATokenToKVPool) or bool(pool.dsa_kv_cache_store_fp8) == raw
            or pool.kv_cache_dim != dim or pool.page_size != PAGE
            or pool.index_head_dim != p["index_head_dim"] or pool.indexer_layer_ids != (0,)):
        raise NotImplementedError(f"Expected single-layer DSA FP8 cache ({dim} B/row) and index-K pages")
    if (not b.use_dsa or b.dsa_index_topk != p["index_topk"]
            or b.num_q_heads != p["num_attention_heads"] or b.token_to_kv_pool is not pool
            or runner.model.layer.self_attn.indexer is None):
        raise RuntimeError("DAS did not initialize the requested DSA indexer")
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
            attn.indexer._store_index_k_cache(forward_batch=SimpleNamespace(out_cache_loc=loc),
                                              layer_id=0, key=key,
                                              out_cache_loc=loc, act_quant=act_quant)
    layout = "packed_mla" if pool.dsa_kv_cache_store_fp8 else "raw_mla"
    return [dict(name=name, shape=list(buf.shape), stride=list(buf.stride()),
                 dtype=str(buf.dtype), shared=False)
            for name, buf in ((layout, kv), ("index_k", index))]


def snapshot(torch, runner, locations):
    kv, index = _stores(runner.token_to_kv_pool)
    saved = []
    for buf, ids in ((kv, locations), (index, torch.unique(locations // PAGE))):
        target = buf.view(torch.uint8) if buf.element_size() == 1 else buf
        saved.append((target, ids, target.index_select(0, ids)))
    return saved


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
            return out
        return witness

    with ExitStack() as stack:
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
