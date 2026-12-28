"""Device-only execution. A process owns one compatible group and one GPU."""
import copy
from contextlib import nullcontext
import importlib
import json
import os
from pathlib import Path
from statistics import mean, median
import time
import traceback

from module_capture import Capture
from module_profile import profile_forward


def log(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _observe(case, step, out, session):
    n = sum(step["query_lens"])
    v4 = case.get("family") == "v4"
    shape = [n, case["hidden_size"]]
    if v4 or case.get("family") == "hy4":
        shape.insert(1, case["native"]["params"]["hc_mult"])
    if list(out.shape) != shape:
        raise RuntimeError(f"module output {list(out.shape)} != {shape}")
    observed = copy.deepcopy(session.metadata["observed"])
    observed["output_shape"] = list(out.shape)
    if case.get("family") == "vision":
        # VisionAttention bypasses RadixAttention. Verify the physical Q/K/V
        # at the selected vision kernel when sampling is enabled.
        observed["vision_backend"] = session.metadata["vision_backend"]
        return observed
    actual = observed.get("attention")
    if not actual or len(actual) != 3 or not actual[0]:
        raise RuntimeError("no native attention invocation observed")
    heads, kv = case["q_heads"], case["kv_heads"]
    dim, v = case["head_dim"], case["v_dim"]
    if v4:
        # V4 dispatches directly to the backend. A fused SWA write may leave
        # no K/V arguments. The native query can have padded physical heads.
        observed["branch"] = "dsv4"
        if observed["compress_ratio"] != case["native"]["compress_ratio"] or not observed["shared_kv"]:
            raise RuntimeError("unexpected V4 compression ratio or unshared KV")
        q = actual[0]["shape"]
        if len(q) != 3 or q[0] != n or q[1] < heads or q[2] != dim:
            raise RuntimeError(f"unexpected V4 Q {q}, expected at least {heads} heads")
        observed["query_head_padding"] = q[1] - heads
        heads = q[1]
        if observed.get("save_kv_cache") and any(x is None for x in actual[1:]):
            raise RuntimeError("V4 cache write requires shared KV")
    elif case.get("layout") == "absorbed_mla":
        spec = case["spec"]
        if observed.get("q_rope"):
            dim = v
            observed["branch"] = "split_mla"
            rope = observed["q_rope"]["shape"]
            if rope not in ([n, heads, spec["rope"]], [n, heads * spec["rope"]]):
                raise RuntimeError(f"unexpected split MLA rotary shape {rope}")
        elif actual[0]["shape"][-1] in (spec["nonrope"] + spec["rope"],
                                        heads * (spec["nonrope"] + spec["rope"])):
            dim, v, kv = spec["nonrope"] + spec["rope"], spec["o_width"], heads
            observed["branch"] = "expanded_mha"
        else:
            observed["branch"] = "absorbed_mla"
    for i, (x, h, d) in enumerate(zip(actual, (heads, kv, kv), (dim, dim, v))):
        if x is None:
            # The fused write path has already committed K/V to the native pool.
            observed["kv_input"] = "cache"
            continue
        lengths = {n}
        if i and observed.get("branch") == "expanded_mha":
            # FA3 MHA_ONE_SHOT may materialize K/V for the prefix as well.
            lengths.add(n + sum(step["prefix_lens"]))
        if not any(x["shape"] in ([size, h, d], [size, h * d]) for size in lengths):
            raise RuntimeError(f"unexpected native attention input {x} for {[n, h, d]}")
    # Native ROCm DSA can fuse RoPE with a cache write and hand RadixAttention
    # an already quantized Q. The module activation itself is still BF16.
    q_dtype = actual[0]["dtype"].split(".")[-1]
    fused_fp8 = (case.get("backend") == "dsa" and observed.get("kv_input") == "cache"
                 and observed.get("dsa_impl") in ("triton", "tilelang")
                 and q_dtype in ("float8_e4m3fn", "float8_e4m3fnuz"))
    if q_dtype != case["dtype"] and not fused_fp8:
        raise RuntimeError(f"Q dtype {actual[0]['dtype']} != {case['dtype']}")
    if case.get("format") == "sizes":
        from module_sglang import MODES
        mode = observed.get("forward_mode")
        if mode != MODES[case["phase"]] or n != case["q_tokens"]:
            raise RuntimeError(f"wrong role or local query count: {mode}, {n} at {case['shape_cell']}")
        # Excel describes the Attention API. RadixAttention can see flattened
        # or split Q, and the final launcher can also see quantized Q.
        if observed["branch"] == "expanded_mha":
            raise NotImplementedError("Expanded MHA cannot verify the worksheet's sparse MLA path")
        if case["family"] == "hy4":
            indices = observed.get("topk_indices") or {}
            if (indices.get("shape") != [n, case["index_topk"]]
                    or indices.get("dtype") != "torch.int32"):
                raise NotImplementedError(f"Unexpected HY4 top-k handoff: {indices}")
        observed["worksheet"] = dict(
            source=case["source"], cell=case["shape_cell"], stage=case["source_stage"],
            role=case["phase"], logical_layer=case["logical_layer"], input_len=case["input_len"],
            q_tokens=n, q_shape=case["logical_shapes"][0], q_dtype=case["logical_dtypes"][0],
            q_at_module=actual[0], transform=observed["branch"], quantized_before_cache=fused_fp8,
            shared_prefix_tokens=case.get("shared_prefix_tokens", 0))
    return observed


def _check_capture(case, step, samples):
    """Check observed physical inputs after native dispatch and transforms."""
    for sample in samples:
        if case.get("backend") == "dsa" and sample.get("host_function") in (
            "triton_sparse_mla_fwd", "triton_sparse_mla_decode_splitk"
        ):
            n, heads = sum(step["query_lens"]), case["q_heads"]
            tensors = sample["tensors"]
            shapes = {"q_nope": [n, heads, case["v_dim"]],
                      "q_rope": [n, heads, case["head_dim"] - case["v_dim"]],
                      "indices": [n, 1, case["kv_len"]]}
            for key, expected in shapes.items():
                if tensors[key]["shape"] != expected:
                    raise RuntimeError(f"DSA {key} differs from planned {expected}: {tensors[key]}")
            kv = tensors["kv"]
            if (kv["shape"][1:] != [1, case["head_dim"]]
                    or not kv["dtype"].startswith(case["kv_dtype"].replace("fp8_", "float8_"))):
                raise RuntimeError(f"unexpected DSA KV layout {kv}")
            continue
        if sample.get("host_function", "").startswith("fused_gather_attn_decode_dsv4"):
            q = sample["tensors"]["q"]
            shape = q["shape"]
            if (len(shape) != 3 or shape[0] != sum(step["query_lens"])
                    or shape[1] < case["q_heads"] or shape[2] != case["head_dim"]
                    or q["dtype"] != case["dtype"]):
                raise RuntimeError(f"unexpected V4 host Q {q}")
            continue
        if case.get("backend") in ("dsa", "dsv4") and sample["target"].split(":")[-1] in (
            "flash_mla_with_kvcache", "flash_mla_sparse_fwd", "sparse_prefill_fwd", "triton_fp8_attention_fwd"
        ):
            tensors = sample["tensors"]
            # FlashMLA may compact valid tokens or pad the head count. Its
            # index width describes selected keys, never the full KV history.
            q = tensors.get("q") or tensors.get("q_input")
            if q:
                shape = q["shape"]
                if (len(shape) not in (3, 4) or shape[0] < 1
                        or shape[-2] < case["q_heads"] or shape[-1] != case["head_dim"]):
                    raise RuntimeError(f"unexpected sparse attention Q {shape}")
            indices = tensors.get("indices") or tensors.get("indices_input")
            if indices and case["backend"] == "dsa" and indices["shape"][-1] != case["kv_len"]:
                raise RuntimeError(f"unexpected DSA index width {indices['shape']}")
            continue
        if sample["target"].startswith("sglang.srt.layers.attention.vision:"):
            expected = [sum(step["query_lens"]), case["q_heads"], case["head_dim"]]
            tensors = list(sample["tensors"].values())[:3]
            if len(tensors) < 3 or any(t["shape"] != expected or t["dtype"] != case["dtype"]
                                       for t in tensors):
                raise RuntimeError(f"unexpected vision Q/K/V inputs {tensors}")
            continue
        if not sample["target"].startswith("sglang.kernels.ops.attention."):
            continue
        values = sample["tensors"]
        q = values.get("q", values.get("q_extend"))
        if not q or "k_buffer" not in values:
            continue
        expected = [sum(step["query_lens"]), case["q_heads"], case["head_dim"]]
        if q["shape"] != expected or q["dtype"] != case["dtype"]:
            raise RuntimeError(f"captured Q {q} differs from planned {expected} {case['dtype']}")
        for key in ("k_buffer", "v_buffer"):
            if key == "v_buffer" and key not in values and case.get("layout") == "absorbed_mla":
                continue
            dtype = values[key]["dtype"]
            wanted = case["kv_dtype"].replace("fp8_", "float8_")
            if not dtype.startswith(wanted):
                raise RuntimeError(f"{key} is {dtype}, expected {wanted}")


def _run_case(session, capture, case, args, folder, result):
    import torch
    sync = torch.cuda.synchronize
    times, traces = [], []
    result.update(traces=traces, measured_forwards=0, profile="OFF", capture="OFF")
    result["layout"] = "SYNTHETIC_INPUT"
    result["logical_shapes"] = case["logical_shapes"]
    result["logical_dtypes"] = case["logical_dtypes"]
    result["source"] = case["source"]
    result["target_rows"] = case["targets"]
    result["replay"] = "PENDING_DEVICE" if case["targets_to_capture"] else "N/A"
    result["path"] = "native_module"
    initial = len(capture.records)
    trace_hosts = any(t.get("trace_launches") for t in case["targets_to_capture"])
    warmed = set()
    for step in case["steps"]:
        token = (step["round"], step["substep"])
        record = dict(step, id=case["id"], backend=args.backend, module=case["module"],
                      requested_backend=case.get("requested_backend"), backend_reason=case.get("backend_reason"),
                      phase=case["phase"], rank=case["rank"], row=case["row"])
        sync()
        start = time.perf_counter()
        forward = session.prepare(case, step)
        restore = getattr(forward, "restore", lambda: None)
        sync()
        record["prepare_ms"] = (time.perf_counter() - start) * 1000
        is_dsa = case.get("backend") == "dsa"
        if is_dsa:
            observed = session.metadata["observed"]
        signature = (tuple(step["query_lens"]), step["substep"])
        if signature not in warmed:
            start = time.perf_counter()
            with capture.discover(case) if trace_hosts and args.warmup else nullcontext():
                for _ in range(args.warmup):
                    restore()
                    forward()
                sync()
            record["warmup_ms"] = (time.perf_counter() - start) * 1000
            warmed.add(signature)
        if is_dsa:
            warmup_calls = observed.get("dsa_calls", 0)
        if step["measure"]:
            latencies = []
            for _ in range(args.repeat):
                restore()
                sync()
                start = time.perf_counter()
                out = forward()
                sync()
                latencies.append((time.perf_counter() - start) * 1000)
            record["observed"] = _observe(case, step, out, session)
            if is_dsa:
                record["dsa_options"] = session.metadata["dsa_options"]
                for key in ("dsa_prefill_backend", "dsa_decode_backend"):
                    record[key] = session.metadata[key]
                # Keep validation (including the device sync) outside the timer.
                if not torch.isfinite(out).all().item():
                    raise RuntimeError("DSA module produced non-finite output")
            record["latencies_ms"] = latencies
            result["measured_forwards"] += 1
            times.extend(latencies)
            del out
        if is_dsa:
            measured_calls = observed.get("dsa_calls", 0)
        if step["profile"]:
            try:
                restore()
                traces.append(dict(round=token[0], substep=token[1],
                    **profile_forward(session, case, step, forward, args, args.trace_dir)))
                if result["profile"] != "FAILED":
                    missing = sum(t.get("kernels") == 0 for t in traces)
                    result["profile"] = ("NO_DEVICE_EVENTS" if missing == len(traces)
                                         else "PARTIAL" if missing else "VERIFIED")
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                result["profile"] = "FAILED"
                result["profile_error"] = str(exc)
                traceback.print_exc()
        if is_dsa:
            profiled_calls = observed.get("dsa_calls", 0)
        if step["measure"] and case["targets_to_capture"]:
            start_index = len(capture.records)
            hits = len(capture.hits)
            dump_start = time.perf_counter()
            try:
                result["capture"] = "PENDING"
                restore()
                sync()
                reset_rng = forward.snapshot_rng() if trace_hosts and hasattr(forward, "snapshot_rng") else None
                with capture.measure(case, step):
                    forward()
                    sync()
                if trace_hosts and capture.missed:
                    # A launch discovered after function entry cannot be dumped
                    # retroactively. Re-run this step once, only for missed hosts.
                    retry = capture.missed.copy()
                    retry_start = time.perf_counter()
                    record["retry_hosts"] = sorted(retry)
                    restore()
                    if reset_rng:
                        reset_rng()
                    sync()
                    with capture.measure(case, step, only=retry):
                        forward()
                        sync()
                    record["retry_ms"] = (time.perf_counter() - retry_start) * 1000
                _check_capture(case, step, capture.records[start_index:])
            except BaseException:
                result["capture"] = "FAILED"
                raise
            finally:
                record["dump_ms"] = (time.perf_counter() - dump_start) * 1000
                for sample in capture.records[start_index:]:
                    log(folder / "captures.jsonl", sample)
                record["hits"] = capture.hits[hits:]
                record["samples"] = len(capture.records) - start_index
                if record["samples"] and result["capture"] != "FAILED":
                    result["capture"] = "RECORDED"
        if is_dsa:
            record["dsa_calls_by_pass"] = dict(
                warmup=warmup_calls, benchmark=measured_calls - warmup_calls,
                profile=profiled_calls - measured_calls, dump=observed.get("dsa_calls", 0) - profiled_calls)
        log(folder / "forwards.jsonl", record)
        del forward
    if not times:
        raise RuntimeError("no successful measured forwards")
    result["latency_ms"] = dict(samples=len(times), mean=mean(times), median=median(times))
    result["forward"] = "VERIFIED"
    if case["targets_to_capture"]:
        chosen = capture.records[initial:]
        names = {x["target"] for x in chosen if Path(x["path"]).stat().st_size > 0}
        required = {t["module"] + ":" + t["function"] for t in case["targets_to_capture"]
                    if not t.get("optional")}
        candidates = {t["module"] + ":" + t["function"] for t in case["targets_to_capture"]
                      if t.get("optional")}
        hosts = [x for x in chosen if x.get("host_function") and x["target"] in names]
        satisfied = names | {x["launch_scope"] for x in hosts}
        missing = required - satisfied
        if hosts:
            result["kernels_verified"] = all(x["kernels_verified"] for x in hosts)
            result["kernel_verification_warnings"] = sorted({
                x["kernel_verification_reason"] for x in hosts if not x["kernels_verified"]})
            for warning in result["kernel_verification_warnings"]:
                print(f'{case["id"]}: retained PT, kernel list unverified: {warning}', flush=True)
        result.update(actual_targets=sorted(names), sample_count=len(chosen),
                      new_files=sum(int(s["new"]) for s in chosen))
        if not names or missing or (candidates and not candidates.intersection(satisfied)):
            result["capture"] = "FAILED"
            raise RuntimeError(f"No verified input dump for {missing or candidates}. "
                               f"Unavailable symbols: {capture.unavailable}")
        unmatched = [s for s in chosen if not s.get("replay_match", True)]
        if unmatched:
            result.update(capture="REUSED_UNVERIFIED", replay="UNVERIFIED",
                          replay_warnings=sorted({s.get("replay_reason") or "Sample mismatch"
                                                  for s in unmatched}))
            for warning in result["replay_warnings"]:
                print(f'{case["id"]}: reused PT, replay unverified: {warning}', flush=True)
        else:
            result["capture"] = "VERIFIED"
    if result["profile"] == "FAILED":
        raise RuntimeError(result["profile_error"])
    result["status"] = "EXECUTED"


def _capture_for_group(cases, args, resolved=None):
    if args.backend == "dsa":
        if cases[0].get("family") == "hy4":
            from module_models import hy4 as dsa
        else:
            from module_models import glm_dsa as dsa
        # The offline candidates cannot predict the device's choice. DSA looks
        # up the selected entry at forward time. Bind it after resolution and
        # never copy resolved values back into the user's ServerArgs options.
        effective = {k: resolved[k] for k in dsa.DSA_FIELDS}
        for case in cases:
            active = {**case, **effective}
            dsa.preflight(active)
            for key in ("targets_to_capture", "profile_targets"):
                targets = case.get(key, [])
                if any(t.get("optional") for t in targets):
                    case[key] = (dsa.attention_targets(case["phase"], active)
                                 + [t for t in targets if not t.get("optional")])
    elif args.backend == "dsv4":
        from module_models import deepseek_v4
        deepseek_v4.configure_worker(cases)
    targets = [t for c in cases for t in c["targets_to_capture"]]
    capture = Capture(targets, args.dump_root, cases[0]["stage"])
    capture.install()
    return capture


def execute(cases, args, folder):
    # DAS reads this at module import. The local V4 weights are BF16.
    if args.backend == "dsv4":
        os.environ.setdefault("SGLANG_OPT_FP8_WO_A_GEMM", "0")
    from module_native import preflight
    from module_source import bootstrap, load_native
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP device unavailable")
    # Bind the external registry before importing any SGLang backend.
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "module_models"
    os.environ.setdefault("SGLANG_ROCM_USE_AITER_MOE", "0")
    from module_sglang import Session

    capture = None
    free, total = torch.cuda.mem_get_info()
    session = None
    resolved = None
    try:
        for case in cases:
            result = dict(id=case["id"], phase=case["phase"], module=case["module"], row=case["row"],
                          runtime_group=case["runtime_group"], public_group=case["public_group"],
                          source_group=case["group"],
                          rank=case["rank"], derived=case["derived"], backend=args.backend,
                          requested_backend=case["requested_backend"], backend_reason=case["backend_reason"],
                          source=case["source"], target_rows=case["targets"], capture="OFF", profile="OFF",
                          memory=case["memory"], free_bytes=free, total_bytes=total,
                          differences=case["differences"], forward="PENDING_DEVICE")
            try:
                bootstrap()
                if args.backend == "dsa":
                    preflight(args.backend, case)
                    result["dsa_options"] = args.dsa_options
                    if args.check:
                        if resolved is None:
                            from module_sglang import resolve_dsa
                            resolved = resolve_dsa(case, args.seed)
                        result.update(resolved)
                else:
                    preflight(args.backend)
                if capture is None and (args.backend != "dsa" or args.check):
                    capture = _capture_for_group(cases, args, resolved)
                if case.get("flashmla_target"):
                    result["flashmla_target"] = case["flashmla_target"]
                    if case["kv_dtype"] != "fp8_e4m3":
                        raise NotImplementedError("HCU Triton MLA requires FP8 E4M3 KV")
                _, result["native"] = load_native(case["native"])
                if case["memory"]["weights"] + case["memory"]["cache"] > free:
                    result.update(status="SKIPPED_OOM", reason="weights plus KV exceed free device memory")
                elif args.check:
                    import sglang
                    check = capture.check_launchers(case)
                    if check is not None:
                        result["launch_probe"] = check
                        print(f'{case["id"]} launch preflight: {check}', flush=True)
                    bench = importlib.import_module("sglang.benchmark.one_batch")
                    model = importlib.import_module("module_models.entry")
                    if not model.EntryClass or not callable(bench.load_model):
                        raise RuntimeError("DAS single batch entry unavailable")
                    result.update(status="CHECKED", version=getattr(sglang, "__version__", "unknown"),
                                  benchmark=bench.__file__, registry=str(model.EntryClass))
                else:
                    if session is None:
                        start = time.perf_counter()
                        session = Session(case, args.backend, args.seed)
                        torch.cuda.synchronize()
                        result["load_ms"] = (time.perf_counter() - start) * 1000
                    if capture is None:
                        capture = _capture_for_group(cases, args, session.metadata)
                    case["runtime_native_sha256"] = session.metadata["native"]["sha256"]
                    torch.cuda.reset_peak_memory_stats()
                    with torch.inference_mode(), session.observe(case):
                        _run_case(session, capture, case, args, folder, result)
                    result["peak_bytes"] = torch.cuda.max_memory_allocated()
            except Exception as exc:
                if result["forward"] != "VERIFIED":
                    result["forward"] = "INCOMPLETE" if "measured_forwards" in result else "NOT_RUN"
                if result.get("capture") == "PENDING":
                    result["capture"] = "FAILED"
                status = ("SKIPPED_OOM" if isinstance(exc, torch.cuda.OutOfMemoryError) or
                          "out of memory" in str(exc).lower() else
                          "UNSUPPORTED" if isinstance(exc, NotImplementedError) else "FAILED")
                result.update(status=status, reason=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                if session is not None:
                    result["runtime"] = session.metadata
                log(folder / "cases.jsonl", result)
                print(case["id"], result["status"], result.get("latency_ms", ""),
                      result.get("reason", ""), flush=True)
            if result["status"] in ("FAILED", "SKIPPED_OOM", "UNSUPPORTED") and not args.check:
                break  # parent starts a clean worker for the remainder
    finally:
        if capture is not None:
            capture.close()
