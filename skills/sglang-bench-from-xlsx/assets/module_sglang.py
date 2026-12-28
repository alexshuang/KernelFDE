"""Single-device DAS one_batch adapter. No Torch imports on the generator."""

import copy
import json
import os
import random
import tempfile
from contextlib import contextmanager, nullcontext
from itertools import accumulate
from pathlib import Path


ARCH = "XlsxModuleForCausalLM"
MODES = {
    "prefill": "EXTEND",
    "decode": "DECODE",
    "draft_decode": "DECODE",
    "target_verify": "TARGET_VERIFY",
    "dspark": "TARGET_VERIFY",
    "draft_extend": "DRAFT_EXTEND_V2",
}
BACKENDS = {"triton": "TritonAttnBackend", "fa3": "FlashAttentionBackend",
            "dsa": "DeepseekSparseAttnBackend", "dsv4": "DeepseekV4AttnBackend"}


def _special(case):
    if case["family"] == "hy4":
        from module_models import hy4
        return hy4
    if case["family"] == "glm":
        from module_models import glm_dsa
        return glm_dsa
    if case["family"] == "v4":
        from module_models import deepseek_v4
        return deepseek_v4
    return None


def _mla(case):
    return (case["head_dim"], case["v_dim"], case["kv_heads"]) == (576, 512, 1)


def _config(case):
    # LlamaConfig is a local, tokenizer-free config carrier. Only the registered
    # external architecture is allowed to instantiate a model.
    cfg = dict(
        architectures=[ARCH], model_type="llama", num_hidden_layers=1,
        hidden_size=case["hidden_size"], intermediate_size=case["hidden_size"],
        num_attention_heads=case["q_heads"], num_key_value_heads=case["kv_heads"],
        head_dim=case["head_dim"], v_head_dim=case["v_dim"], torch_dtype=case["dtype"],
        max_position_embeddings=case["max_context"], vocab_size=case.get("native", {}).get("vocab_size", 256),
        workload={k: v for k, v in case.items() if k not in
                  ("steps", "chunks", "previous_op", "targets_to_capture")},
    )
    if _mla(case):
        spec = case.get("spec", {})
        cfg.update(kv_lora_rank=case["v_dim"], q_lora_rank=spec.get("q_rank", 1536),
                   qk_nope_head_dim=spec.get("nonrope", 128), v_head_dim=spec.get("o_width", 128),
                   qk_rope_head_dim=case["head_dim"] - case["v_dim"])
    if case["family"] == "v4":
        return _special(case).configure(case, cfg)
    if case["family"] in ("glm", "hy4"):
        cfg.update(_special(case).model_config(case))
    return cfg


def _token_budget(case, page):
    """Reserve the largest step plus independently rounded tails for all rows."""
    n = case["max_requests"]
    if page < 1 or min(n, case["max_tokens"], case["max_context"]) < 1:
        raise ValueError("invalid pool capacity")
    total = max(2 * n, case["max_tokens"] + n * (page - 1), case["max_context"])
    if case.get("physical_tokens"):
        total = max(2 * n, case["physical_tokens"], case["max_context"])
    return ((total + page - 1) // page) * page


def _server_options(case, backend, seed, path):
    if backend not in BACKENDS:
        raise ValueError(f"unsupported backend: {backend}")
    if backend in ("dsa", "dsv4") or case["family"] in ("glm", "v4", "hy4"):
        from module_native import resolve_backend
        _, _, problem = resolve_backend(case, backend)
        if problem:
            raise ValueError(problem)
    if case["phase"] not in MODES:
        raise ValueError(f"unknown forward phase: {case['phase']}")
    dtype, cache = case["dtype"], case["kv_dtype"]
    if dtype not in ("bfloat16", "float16"):
        raise ValueError(f"unsupported computation dtype {dtype}")
    if cache in (dtype, "auto"):
        cache = "auto"
    elif cache not in ("fp8_e4m3", "fp8_e5m2"):
        raise ValueError(f"unsupported KV type {cache} for {dtype}")
    options = dict(
        model_path=str(path), load_format="dummy", skip_tokenizer_init=True,
        tp_size=1, pp_size=1, dp_size=1, ep_size=1, random_seed=seed,
        attention_backend=backend, disable_cuda_graph=True,
        disable_radix_cache=True, disable_flashinfer_autotune=True,
        context_length=case["max_context"], max_running_requests=case["max_requests"],
        max_prefill_tokens=max(16384, case["max_queries"]),
        chunked_prefill_size=-1, dtype=dtype, kv_cache_dtype=cache,
        mem_fraction_static=float(case.get("mem_fraction_static") or 0.7),
        max_total_tokens=_token_budget(case, case.get("page_size") or 1),
    )
    if case.get("page_size"):
        options["page_size"] = case["page_size"]
    if _mla(case):
        options["disable_shared_experts_fusion"] = True
    if case["family"] == "vision":
        options["mm_attention_backend"] = "triton_attn" if backend == "triton" else "fa3"
    if case["phase"] not in ("prefill", "decode"):
        if (case.get("draft_topk") or 1) != 1:
            raise ValueError("only top-k 1 speculative chains are supported")
        # Configure the real attention backend's top-k gates and verify width
        # without launching speculative workers or loading a second checkpoint.
        dspark = case["family"] == "v4"
        drafts = int(case["draft_tokens"])
        options.update(speculative_num_steps=1 if dspark else drafts,
                       speculative_eagle_topk=1,
                       # DSpark's draft block uses gamma, but the backend
                       # reads a global verify width of gamma + 1 on both roles.
                       speculative_num_draft_tokens=drafts + 1)
    special = _special(case)
    if special:
        special.options(case, options)
    return options


@contextmanager
def _loading(bench, case):
    """Adapt only the isolated benchmark process for the duration of load_model."""
    original_get_tokenizer = bench.get_tokenizer
    derive = bench.ModelConfig._derive_model_shapes

    def derive_module(config):
        derive(config)
        if config.hf_config.architectures != [ARCH]:
            return
        # DAS classifies MLA by a hard-coded list of full checkpoint classes.
        # The external class instead has a single, explicit absorbed MLA layer.
        from sglang.srt.configs.model_config import AttentionArch
        config.attention_arch = AttentionArch.MLA
        config.head_dim = 256  # native DeepseekV2 / Kimi model_config._derive_model_shapes
        config.v_head_dim = case.get("spec", {}).get("o_width", 128)
        config.kv_lora_rank = config.swa_kv_lora_rank = case["v_dim"]
        config.qk_rope_head_dim = config.swa_qk_rope_head_dim = case["head_dim"] - case["v_dim"]
        config.qk_nope_head_dim = case.get("spec", {}).get("nonrope", 128)
        config.index_head_dim = None
        config.scaling = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5

    try:
        if _mla(case) and case["family"] not in ("glm", "hy4"):
            bench.ModelConfig._derive_model_shapes = derive_module
        # Both supported versions call this unconditionally after loading.
        bench.get_tokenizer = lambda *a, **kw: None
        yield
    finally:
        bench.get_tokenizer = original_get_tokenizer
        bench.ModelConfig._derive_model_shapes = derive


def _resolve_args(bench, options, case):
    """Keep the input record pristine, including absent DSA overrides."""
    try:
        args = bench.ServerArgs(**options)
        args.resolve_once()
    except ValueError as exc:
        # DAS builds differ on which platforms support FP8 with learnable
        # sinks. Preserve the requested cache and let the active resolver decide.
        if (case.get("family") == "hy4" and options.get("kv_cache_dtype") == "fp8_e4m3"
                and "sink" in str(exc).lower() and "kv" in str(exc).lower()):
            raise NotImplementedError(
                f"Installed DAS rejects HY4 sinks with FP8 KV on this device. "
                f"Use a compatible HCU build. Original error: {exc}") from exc
        raise
    if hasattr(bench, "resolving_view"):
        # f0de515110 keeps declarations in a separate overlay. In particular
        # args.page_size can remain None after a successful resolve_once.
        from sglang.srt.arg_groups.model_override_base import attention_backends_of
        cfg = bench.resolving_view(args)
        backends = attention_backends_of(cfg)
    else:  # DAS a031c979a4
        cfg = args
        backends = args.get_attention_backends()
    if backends != (options["attention_backend"],) * 2:
        raise NotImplementedError(f"DAS changed the requested backend to {backends}")
    if options.get("page_size") and cfg.page_size != options["page_size"]:
        raise NotImplementedError(f"DAS changed the requested page size to {cfg.page_size}")
    if options["attention_backend"] == "dsa":
        _special(case).check_resolved(cfg, options)
    return args, cfg


def resolve_dsa(case, seed):
    """Preflight a GLM case through the installed DAS resolver without publishing it."""
    from sglang.benchmark import one_batch as bench

    with tempfile.TemporaryDirectory(prefix="sglang-xlsx-check-") as directory:
        path = Path(directory)
        (path / "config.json").write_text(json.dumps(_config(case)), encoding="utf-8")
        options = _server_options(case, "dsa", seed, path)
        _, cfg = _resolve_args(bench, options, case)
        keys = _special(case).DSA_FIELDS
        return dict(dsa_options={k: options[k] for k in keys if k in options},
                    **{k: getattr(cfg, k) for k in keys})


def _load(bench, options, case):
    args, cfg = _resolve_args(bench, options, case)
    # A native page size may only be known after resolution. Rebuild the
    # declaration with the aligned budget before publishing worker config.
    capacity = _token_budget(case, cfg.page_size)
    if capacity != options["max_total_tokens"]:
        args, cfg = _resolve_args(bench, dict(options, max_total_tokens=capacity), case)
        if capacity != _token_budget(case, cfg.page_size):
            raise RuntimeError("DAS changed the page size after KV budget alignment")
    bench._set_envs_and_config(args)
    ports = bench.PortArgs.init_new(args)
    if hasattr(bench, "_init_process_global_configs"):
        # Follow one_batch.latency_test. The one-rank worker is its own
        # scheduler. ModelRunner and its layers read this published config.
        ranks = bench.SpawnRanks(
            world_rank=bench.spawn_world_rank(args, tp_rank=0, pp_rank=0), gpu_id=0)
        bench.publish(args, role="scheduler", ranks=ranks)
        bench._init_process_global_configs()
    else:
        bench.initialize_moe_config(args)
        bench.initialize_fp8_gemm_config(args)
        bench.initialize_fp4_gemm_config(args)
    wrapped, _ = bench.load_model(args, ports, gpu_id=0, tp_rank=0)
    return wrapped.torch_runner


def _initialize(bench, options, case):
    from module_models.entry import EntryClass
    from sglang.srt.models.registry import ModelRegistry

    # An earlier import by a capture hook may have initialized this registry.
    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register("module_models", strict=True)
    if ModelRegistry.resolve_model_cls([ARCH])[0] is not EntryClass:
        raise RuntimeError(f"unexpected registration for {ARCH}")
    special = _special(case)
    registration = nullcontext()
    if case["family"] in ("glm", "hy4"):
        registration = special.registration(case, ModelRegistry, EntryClass)
    elif case["family"] == "v4":
        registration = special.loading(bench, case, EntryClass)
    with registration, _loading(bench, case):
        runner = _load(bench, options, case)
    if type(runner.model) is not EntryClass or runner.model_config.num_hidden_layers != 1:
        raise RuntimeError("SGLang did not load the one-block external model")
    backend = runner.attn_backend
    expected = options["attention_backend"]
    if expected == "dsv4":
        # V4 has separate native GPU/HIP backend classes and SWA pool checks.
        special.validate(runner, case, options)
        return runner
    if type(backend).__name__ != BACKENDS[expected] or (
        expected == "fa3" and getattr(backend, "fa_impl_ver", 3) != 3
    ):
        raise NotImplementedError(f"requested {expected}, got {type(backend).__name__}")
    if special:
        special.validate(runner, case, options)
        return runner
    if case["family"] == "vision":
        actual = runner.model.layer.attn.qkv_backend_name
        if actual != options["mm_attention_backend"]:
            raise NotImplementedError(f"unexpected vision attention backend {actual}")
    if _mla(case) != runner.use_mla_backend:
        raise RuntimeError("incompatible KV pool for the local block")
    if options.get("speculative_num_draft_tokens"):
        # Verify configuration on the actual backend, not just ServerArgs.
        attr = "num_draft_tokens" if expected == "triton" else "speculative_num_draft_tokens"
        if (getattr(backend, attr, None) != options["speculative_num_draft_tokens"]
                or backend.topk != 1):
            raise RuntimeError(f"{expected} lost the top-k 1 speculative window during initialization")
    if expected == "triton" and case["phase"] == "target_verify" and case["family"] == "qwen":
        # The native shared-KV decision needs the original architecture name.
        # Pass it to the gate only. Changing the class in the loader would
        # trigger hybrid model initialization and an unrelated Mamba pool.
        from sglang.srt.layers.attention import triton_backend
        gate = getattr(triton_backend, "_should_use_verify_shared_kv", None)
        if gate and hasattr(backend, "use_verify_shared_kv"):
            source = copy.copy(runner.model_config)
            source.hf_config = copy.copy(source.hf_config)
            source.hf_config.architectures = ["Qwen3_5MoeForCausalLM"]
            backend.use_verify_shared_kv = gate(
                source, backend.topk, backend.use_mla, backend.use_verify_splitkv
            )
    return runner


def _layout(case, step):
    """Validate the static chain before passing lengths to any device kernel."""
    phase = case["phase"]
    prefix, query = step["prefix_lens"], step["query_lens"]
    positions = step.get("position_lens", prefix)
    if not query or len(query) != len(prefix) or len(query) != len(positions):
        raise ValueError("unaligned or empty request batch")
    if min(prefix) < 0 or min(query) < 1 or min(positions) < 0:
        raise ValueError("invalid KV or position range")
    if phase != "prefill" and len(set(query)) != 1:
        raise ValueError("ragged speculative query windows are unsupported")
    if MODES[phase] == "DECODE" and max(query) != 1:
        raise ValueError("decode requires one query per request")
    if phase in ("target_verify", "draft_extend", "dspark"):
        expected = int(case["draft_tokens"]) + (phase != "dspark")
        if query[0] != expected:
            raise ValueError(f"{phase} window needs {expected} tokens per request")
    total = [p + q for p, q in zip(prefix, query)]
    if (len(query) > case["max_requests"] or max(total) > case["max_context"]
            or sum(total) > case["max_tokens"] or sum(query) > case["max_queries"]):
        raise ValueError("request shape exceeds the planned pool or forward bounds")
    if phase == "draft_decode":
        # FA3 adds i+1 to pre-round lengths, Triton reads the per-step CSR.
        # Eager DSA reads seq_lens directly for DECODE. Only TARGET_VERIFY
        # adds its own width in DeepseekSparseAttnBackend.init_forward_metadata.
        sub = step["substep"]
        seq = [p - sub for p in prefix]
        if min(seq) < 0 or not 0 <= sub < case["draft_tokens"] - 1:
            raise ValueError("invalid draft decode history or substep")
        if case["family"] == "glm":
            seq = total
    else:
        seq = prefix if MODES[phase] == "TARGET_VERIFY" else total
    return prefix, query, positions, total, seq


def _requests(bench, runner, prefix, query, shared=0):
    """Reserve history pages, then let the SGLang allocator extend partial pages."""
    from array import array

    torch, device = bench.torch, runner.device
    pool, allocator = runner.req_to_token_pool, runner.token_to_kv_pool_allocator
    page = runner.page_size
    lengths = [p + q for p, q in zip(prefix, query)]
    if shared < 0 or shared > min(prefix) or shared % page:
        raise ValueError("invalid shared KV prefix")
    required = shared + sum((n - shared + page - 1) // page * page for n in lengths)
    if max(lengths) > pool.req_to_token.shape[1]:
        raise ValueError("requested context exceeds the actual SGLang request table")
    if required > runner.max_total_num_tokens or len(prefix) > pool.size:
        raise torch.cuda.OutOfMemoryError(
            f"need {required} KV slots for {len(prefix)} requests, "
            f"DAS allocated {runner.max_total_num_tokens} slots and {pool.size} requests"
        )
    pool.clear()
    allocator.clear()
    # ReqToTokenPool.clear frees rows but leaves previous columns untouched.
    # FA3 may expose padded columns of this table in a multi-request snapshot.
    pool.req_to_token.zero_()
    # Request objects acquire real request-table slots (the dummy row 0 stays
    # reserved). The prefix is represented directly in the KV table. Avoid
    # constructing millions of unused Python prompt IDs.
    sampling = bench.SamplingParams(temperature=0, max_new_tokens=1)
    reqs = [bench.Req(rid=str(i), origin_input_text="", origin_input_ids=array("q", [1]),
                      sampling_params=sampling) for i in range(len(query))]
    rows = pool.alloc(reqs)
    if rows is None:
        raise torch.cuda.OutOfMemoryError("request pool exhausted")

    reserved = [(p - shared + page - 1) // page * page for p in prefix]
    prefix_slots = allocator.alloc(shared + sum(reserved)) if any(prefix) else None
    if any(prefix) and prefix_slots is None:
        raise torch.cuda.OutOfMemoryError("KV prefix allocation failed")
    last = torch.full((len(rows),), -1, dtype=torch.int64, device=device)
    start = shared
    for i, (row, length, capacity) in enumerate(zip(rows, prefix, reserved)):
        if shared:
            pool.req_to_token[row, :shared] = prefix_slots[:shared]
            last[i] = prefix_slots[shared - 1]
        if length > shared:
            private = length - shared
            pool.req_to_token[row, shared:length] = prefix_slots[start:start + private]
            last[i] = prefix_slots[start + private - 1]
        start += capacity
    if page == 1:
        locations = allocator.alloc(sum(query))
    else:
        pre = torch.tensor(prefix, dtype=torch.int32, device="cpu")
        post = torch.tensor(lengths, dtype=torch.int32, device="cpu")
        locations = allocator.alloc_extend(
            prefix_lens=pre.to(device), prefix_lens_cpu=pre, seq_lens=post.to(device),
            seq_lens_cpu=post, last_loc=last, extend_num_tokens=sum(query),
        )
    if locations is None:
        raise torch.cuda.OutOfMemoryError("KV extend allocation failed")
    offset = 0
    for row, length, count in zip(rows, prefix, query):
        pool.req_to_token[row, length:length + count] = locations[offset:offset + count]
        offset += count
    return rows, locations


def _spec_input(torch, batch, case, step, lengths, rows, table):
    """Synthesize only metadata normally supplied by the other worker."""
    phase = case["phase"]
    if phase in ("prefill", "decode") or (phase == "target_verify" and case["family"] == "v4"):
        # DSpark builds its native target-side DFlashVerifyInput in prepare_batch.
        return None
    from sglang.srt.speculative.eagle_info import (
        EagleDraftExtendInput, EagleDraftInput, EagleVerifyInput,
    )
    width = step["query_lens"][0]
    device = batch.input_ids.device
    if phase == "dspark":
        from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
        return make_draft_block_spec_info(draft_token_num=width, device=device)
    if phase == "draft_decode":
        # Single substep equivalent of the TritonMultiStepDraftBackend top-k 1 CSR.
        return EagleDraftInput(
            kv_indptr=torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32),
            kv_indices=torch.cat([table[row, :n] for row, n in zip(rows, lengths)]).long(),
            num_tokens_per_req=1, num_tokens_for_logprob_per_req=1,
        )
    if phase == "draft_extend":
        accepted = step["accepted"]
        if len(accepted) != len(rows) or min(accepted) < 1 or max(accepted) > width:
            raise ValueError("accepted lengths must include one bonus token")
        n = torch.tensor(accepted, dtype=torch.int32, device=device)
        return EagleDraftExtendInput(
            num_correct_drafts=n - 1, num_accept_tokens=n, draft_token_num=width,
            num_tokens_per_req=width, num_tokens_for_logprob_per_req=width,
            select_index=torch.arange(len(rows), device=device) * width + n - 1,
        )

    # Fixed top-k 1 is a causal chain, so there is no branching tree mask.
    # Retrieval arrays are never consumed here (no token sampler).
    return EagleVerifyInput(
        draft_token=batch.input_ids, custom_mask=None, positions=batch.positions,
        retrieve_index=None, retrieve_next_token=None, retrieve_next_sibling=None,
        retrieve_cum_len=None, spec_steps=case["draft_tokens"], topk=1,
        draft_token_num=width, capture_hidden_mode=batch.capture_hidden_mode,
        seq_lens_sum=batch.seq_lens_sum, seq_lens_cpu=batch.seq_lens_cpu,
    )


def _batch(bench, runner, case, step):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

    torch, device = bench.torch, runner.device
    prefix, query, starts, lengths, seq = _layout(case, step)
    requests = _special(case).requests if case["family"] == "v4" else _requests
    if case.get("shared_prefix_tokens"):
        rows, locations = requests(bench, runner, prefix, query, shared=case["shared_prefix_tokens"])
    else:
        rows, locations = requests(bench, runner, prefix, query)
    phase = case["phase"]
    mode = MODES[phase]
    count = sum(query)
    positions = torch.cat([torch.arange(p, p + n, dtype=torch.int64, device=device)
                           for p, n in zip(starts, query)])
    algorithm = "NONE"
    capture = CaptureHiddenMode.NULL
    if phase not in ("prefill", "decode"):
        algorithm = {"v4": "DSPARK", "kimi": "EAGLE3"}.get(case["family"], "EAGLE")
        if algorithm != "DSPARK":
            capture = (CaptureHiddenMode.LAST if phase == "draft_decode"
                       else CaptureHiddenMode.FULL)
    kwargs = {}
    if mode in ("EXTEND", "DRAFT_EXTEND_V2"):
        kwargs.update(
            extend_num_tokens=count,
            extend_seq_lens=torch.tensor(query, dtype=torch.int32, device=device),
            extend_prefix_lens=torch.tensor(prefix, dtype=torch.int32, device=device),
            extend_start_loc=torch.tensor([0, *accumulate(query[:-1])], dtype=torch.int32, device=device),
            extend_prefix_lens_cpu=prefix, extend_seq_lens_cpu=query,
        )
    if hasattr(bench.ForwardBatch, "global_num_token_non_padded_cpu"):
        # The new eager runner derives the local count itself.
        from sglang.srt.model_executor.forward_batch_info import enable_num_token_non_padded
        kwargs["global_num_token_non_padded_cpu"] = count
        if enable_num_token_non_padded():
            kwargs["global_num_token_non_padded"] = torch.tensor(count, dtype=torch.int32, device=device)
    else:
        kwargs.update(num_token_non_padded=torch.tensor(count, dtype=torch.int32, device=device),
                      num_token_non_padded_cpu=count)
    batch = bench.ForwardBatch(
        forward_mode=getattr(ForwardMode, mode), batch_size=len(rows),
        input_ids=torch.randint(256, (count,), dtype=torch.int64, device=device),
        req_pool_indices=torch.tensor(rows, dtype=torch.int64, device=device),
        seq_lens=torch.tensor(seq, dtype=torch.int32, device=device), seq_lens_sum=sum(seq),
        seq_lens_cpu=torch.tensor(seq, dtype=torch.int32, device="cpu"),
        positions=positions, out_cache_loc=locations,
        spec_algorithm=getattr(bench.SpeculativeAlgorithm, algorithm),
        capture_hidden_mode=capture, **kwargs,
    )
    batch.spec_info = _spec_input(torch, batch, case, step, lengths, rows,
                                  runner.req_to_token_pool.req_to_token)
    if case["family"] in ("v4", "hy4") or case.get("variant") == "glm_5_3":
        _special(case).prepare_batch(bench, runner, case, batch, step)
    if hasattr(batch, "kv_loc_plan"):
        # Mirror ForwardBatch.init_new after the speculative window is known.
        translator = runner.kv_index_translator
        translator.own_plan(batch).bind(batch, translator)
    return batch


def _init_cache(torch, pool):
    """Initialize shared and FP8 backing stores once, with bounded scratch."""
    seen, description = set(), []
    for buf in pool.get_kv_buffer(0):
        ptr = buf.data_ptr()
        description.append({"shape": list(buf.shape), "stride": list(buf.stride()),
                            "dtype": str(buf.dtype), "shared": ptr in seen})
        if ptr in seen:  # MLA v is a slice of the same latent as k.
            continue
        seen.add(ptr)
        rows = max(1, (4 * 1024**2) // buf[0].numel())
        # Preserve DAS's page zero for padded accesses in every physical layout.
        first = pool.page_size if buf.ndim == 3 else 1
        for block in buf[first:].split(rows, dim=0):
            values = torch.randn(block.shape, device=buf.device, dtype=torch.bfloat16)
            block.copy_(values.to(buf.dtype))
    return description


def _snapshot_writes(torch, pool, locations, page_size):
    """Remember just the storage modified by this independent case.

    MHA and absorbed MLA typically use token-major storage. HCU FA3, HND
    and vectorized layouts keep pages on axis 0, with different slot axes
    for K and V. Save whole touched pages in those layouts. Index bytes on
    FP8 builds where index_select/index_copy do not support floating FP8.
    """
    saved, seen = [], set()
    pages = None
    for buf in pool.get_kv_buffer(0):
        if buf.data_ptr() in seen:
            continue  # absorbed MLA V is a view of K
        seen.add(buf.data_ptr())
        if buf.ndim == 3:
            indices = locations
        elif buf.ndim in (4, 5):
            if pages is None:
                pages = torch.unique(locations // page_size)
            indices = pages
        else:
            raise ValueError(f"unknown KV cache layout {tuple(buf.shape)}")
        target = buf.view(torch.uint8) if buf.element_size() == 1 else buf
        saved.append((target, indices, target.index_select(0, indices)))
    return saved


class Session:
    """One compatible group in one child process. Calls use the eager DAS runner."""

    def __init__(self, case, backend, seed):
        os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "module_models"
        import sglang
        from sglang.benchmark import one_batch as bench

        self.bench, self.backend, self.seed = bench, backend, seed
        self.group = case["group"]
        self._dirty = []
        self._model_dir = tempfile.TemporaryDirectory(prefix="sglang-xlsx-")
        path = Path(self._model_dir.name)
        (path / "config.json").write_text(json.dumps(_config(case)), encoding="utf-8")
        options = _server_options(case, backend, seed, path)
        self.runner = runner = _initialize(bench, options, case)
        torch = bench.torch
        torch.manual_seed(seed)
        self.special = _special(case)
        if backend == "dsv4":
            cache = self.special.init_cache(torch, runner, case)
        elif backend == "dsa":
            cache = self.special.init_cache(torch, runner)
        else:
            cache = _init_cache(torch, runner.token_to_kv_pool)
        self.metadata = {
            "sglang_version": str(getattr(sglang, "__version__", "unknown")),
            "benchmark": bench.__file__, "device": str(runner.device), "seed": seed,
            "model_class": type(runner.model).__name__, "layer_count": 1, "cache_layer": 0,
            "load_format": "dummy", "backend": backend,
            "requested_backend": case.get("requested_backend"),
            "backend_reason": case.get("backend_reason"),
            "backend_class": type(runner.attn_backend).__name__,
            "kv_pool": type(runner.token_to_kv_pool).__name__,
            "allocator": type(runner.token_to_kv_pool_allocator).__name__,
            "page_size": runner.page_size,
            "page_size_source": case.get("page_size_source") or (
                "case" if case.get("page_size") else "DAS default"),
            "draft_width": options.get("speculative_num_draft_tokens"),
            "max_total_num_tokens": runner.max_total_num_tokens,
            "cache": cache, "history": "synthetic",
            "native": runner.model.provenance, "observed": runner.model.observed,
            "vision_backend": options.get("mm_attention_backend"),
        }
        if backend == "dsa":
            self.metadata.update(self.special.metadata(runner, options))

    def observe(self, case):
        if self.backend == "dsa":
            return self.special.observe(self.runner, case, self.metadata)
        return nullcontext()

    def prepare(self, case, step):
        if case["group"] != self.group:
            raise ValueError("case belongs to another model group")
        torch, runner = self.bench.torch, self.runner
        with torch.no_grad():
            for buffer, indices, original in self._dirty:
                buffer.index_copy_(0, indices, original)
            self._dirty.clear()
            torch.manual_seed(self.seed + step["round"] * 1009 + step["substep"])
            batch = _batch(self.bench, runner, case, step)
            if self.backend == "dsv4":
                self._dirty = self.special.snapshot(torch, runner, batch)
            elif self.backend == "dsa":
                self._dirty = self.special.snapshot(torch, runner, batch.out_cache_loc)
            else:
                self._dirty = _snapshot_writes(
                    torch, runner.token_to_kv_pool, batch.out_cache_loc, runner.page_size
                )
            runner.model.prepare(case, batch)
            if self.backend == "dsv4" and case.get("candidate_reuse"):
                self.special.prepare_candidates(runner, batch, self._dirty)
            runner.model.observed["forward_mode"] = batch.forward_mode.name
            if self.backend in ("fa3", "dsa"):
                runner.attn_backend.speculative_step_id = step["substep"]
            self.metadata.update(forward_mode=batch.forward_mode.name,
                                 spec_algorithm=batch.spec_algorithm.name,
                                 phase=case["phase"], module=case["module"])

        @torch.no_grad()
        def run():
            if self.backend == "dsa":
                runner.model.observed.pop("dsa_entry", None)
            out = runner.forward(batch).logits_output.hidden_states
            if self.backend == "dsa":
                self.special.check_dispatch(runner, case, batch)
            return out

        def restore():
            runner.model.reset_inputs()
            for buffer, indices, original in self._dirty:
                buffer.index_copy_(0, indices, original)

        def snapshot_rng():
            # Only needed for a late-discovered host on a dump pass. Keep
            # RNG access and any device synchronization out of timed forwards.
            cpu, device = torch.get_rng_state(), torch.cuda.get_rng_state(runner.device)
            python = random.getstate()

            def reset():
                torch.set_rng_state(cpu)
                torch.cuda.set_rng_state(device, runner.device)
                random.setstate(python)
            return reset

        run.restore = restore
        run.snapshot_rng = snapshot_rng
        return run
