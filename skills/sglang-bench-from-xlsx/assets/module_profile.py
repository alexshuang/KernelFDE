"""DAS one_batch profiling around exactly the selected forwards."""
import csv
import gzip
import json
import re
from pathlib import Path

from module_trace import Markers, correlate


DSA_FIELDS = (
    "requested_dsa_prefill_backend", "requested_dsa_decode_backend",
    "dsa_prefill_backend", "dsa_decode_backend", "dsa_stage", "dsa_impl", "dsa_entry",
    "forward_mode",
)


def dsa_fields(case, runtime):
    """Keep user intent separate from configuration resolution and actual dispatch."""
    if case.get("backend") != "dsa":
        return dict.fromkeys(DSA_FIELDS)
    observed = runtime.get("observed", {})
    return {key: (case.get(key.removeprefix("requested_")) if key.startswith("requested_")
                  else observed.get(key, runtime.get(key))) for key in DSA_FIELDS}


PROFILE_FIELDS = (
    "row_kind", "name", "calls", "self_cpu_time_us", "self_cpu_percent", "cpu_total_us",
    "cpu_percent", "cpu_avg_us", "self_device_time_us", "self_device_percent",
    "device_total_us", "device_avg_us", "input_shapes", "host_function", "logical_kernel",
    "kernel", "device", "stream", "correlation", "event_id", "start_us", "duration_us",
    "scope", "implementation",
)

TRITON_FIELDS = (
    "case_id", "row", "module", "phase", "backend", "round", "substep", "batch",
    "q_len", "kv_len", "history_len", "actual_q_lens", "actual_kv_lens",
    "event_id", "host_function", "logical_kernel", "kernel", "device", "stream",
    "start_us", "duration_us", "correlation", "implementation", "scope",
) + DSA_FIELDS


def _number(event, attr):
    """Older Torch versions expose cuda_* instead of device_*."""
    value = getattr(event, attr, None)
    if value is None and "device" in attr:
        value = getattr(event, attr.replace("device", "cuda"), None)
    return value


def _percent(part, total):
    return 100 * part / total if part is not None and total else None


def _device_contribution(event):
    # Match torch.autograd.profiler_util._build_table. Kineto exposes a device
    # time both on the CPU operator and on the corresponding GPU kernel.
    device = str(getattr(event, "device_type", "")).rsplit(".", 1)[-1].lower()
    return ((device == "cpu" and getattr(event, "is_legacy", False))
            or (device in ("cuda", "xpu", "privateuse1", "mtia", "hip")
                and not getattr(event, "is_user_annotation", False)))


def profiler_rows(profiler):
    events = list(profiler.key_averages(group_by_input_shape=True))
    cpu_sum = sum(_number(e, "self_cpu_time_total") or 0 for e in events)
    gpu_sum = sum(_number(e, "self_device_time_total") or 0 for e in events if _device_contribution(e))
    for e in sorted(events, key=lambda e: _number(e, "self_device_time_total") or 0, reverse=True):
        cpu, gpu = _number(e, "cpu_time_total"), _number(e, "device_time_total")
        self_cpu, self_gpu = _number(e, "self_cpu_time_total"), _number(e, "self_device_time_total")
        count = e.count
        shapes = getattr(e, "input_shapes", None)
        yield dict(row_kind="profiler", name=e.key, calls=count,
                   self_cpu_time_us=self_cpu, self_cpu_percent=_percent(self_cpu, cpu_sum),
                   cpu_total_us=cpu, cpu_percent=0 if getattr(e, "is_async", False) else _percent(cpu, cpu_sum),
                   cpu_avg_us=cpu / count if count and cpu is not None else None,
                   self_device_time_us=self_gpu, self_device_percent=_percent(self_gpu, gpu_sum),
                   device_total_us=gpu, device_avg_us=gpu / count if count and gpu is not None else None,
                   input_shapes=json.dumps(shapes, ensure_ascii=False, default=str) if shapes else "")


def _extract(path, markers):
    path = Path(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    rows, targets, status, reason = correlate(events, markers)
    if not rows:
        reason = (f"{path} contains no timed device kernel events. "
                  "Check the target PyTorch/Kineto HIP or CUDA activity support.")
        if markers is None:
            raise RuntimeError(reason)
        # The console may still have a valid CPU table. Export it, explicitly
        # withholding device verification and all target aggregates.
        print(reason, flush=True)
        status = "UNVERIFIED"
    with (path.parent / "kernels.csv").open("w", newline="", encoding="utf-8") as f:
        columns = ["kernel", "device", "stream", "start_us", "duration_us", "correlation", "scope"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["start_us"]))
    return len(rows), targets, status, reason


def extract_kernels(path):
    """Export all timed device events from an existing trace."""
    return _extract(path, None)[0]


def _profile_suffix(case, backend, step):
    suffix = f"{case['id']}_{backend}"
    index, sub = step["round"], step["substep"]
    scheduled = case.get("steps", ())
    if index or any(s.get("profile") and s["round"] != index for s in scheduled):
        suffix += f"_step{index}"
    if sub or case.get("substeps", 1) > 1 or any(
        s.get("profile") and s["round"] == index and s["substep"] != sub for s in scheduled
    ):
        suffix += f"_sub{sub}"
    return suffix


def _write_triton(path, targets, case, backend, step, dispatch=None):
    # The sheet's KV axis may describe a sparse selection (e.g. SWA width).
    # Keep each request's scheduled context including the current query separately.
    query = step.get("query_lens", [])
    lengths = [p + q for p, q in zip(step.get("prefix_lens", []), query)]
    context = dict(case_id=case["id"], row=case.get("row"), module=case["module"],
                   phase=case["phase"], backend=backend, round=step["round"], substep=step["substep"],
                   batch=case.get("batch"), q_len=case.get("q_len"), kv_len=case.get("kv_len"),
                   history_len=case.get("history_len"), actual_q_lens=json.dumps(query),
                   actual_kv_lens=json.dumps(lengths))
    context.update(dispatch or {})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRITON_FIELDS, extrasaction="ignore")
        writer.writeheader()
        # correlate() has already required a unique runtime launch, attention
        # scope and device symbol. A backend name alone proves none of these.
        for event in targets:
            if event["implementation"] == "triton":
                writer.writerow({**event, **context})


def profile_forward(session, case, step, forward, args, directory):
    import torch

    suffix = _profile_suffix(case, args.backend, step)
    directory = (Path(directory) / suffix).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.profile_prefix)
    trace = directory / f"{prefix}_{suffix}.trace.json.gz"
    activities = ("CPU", "GPU")
    bench = session.bench
    torch.cuda.synchronize()
    markers = Markers(torch.profiler.record_function)
    with markers.install(session, case):
        profiler = bench.start_profile(activities, profile_record_shapes=args.profile_record_shapes,
                                       rank_print=print, trace_filename=str(trace))
        if profiler is None:
            raise RuntimeError("one_batch.start_profile returned no Torch profiler")
        case["_profile"] = True
        try:
            with torch.profiler.record_function(f"sglang/{case['module']}/{suffix}"):
                forward()
                torch.cuda.synchronize()
        finally:
            case.pop("_profile", None)
            bench.stop_profile(profiler, activities, rank_print=print, save_trace=True,
                               trace_filename=str(trace), stage=case["phase"])
    count, targets, status, reason = _extract(trace, markers)
    output = directory / "profile.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PROFILE_FIELDS)
        writer.writeheader()
        writer.writerows(profiler_rows(profiler))
        writer.writerows(targets)
    triton_csv = directory / "triton_kernels.csv"
    dispatch = dsa_fields(case, getattr(session, "metadata", {}))
    _write_triton(triton_csv, targets, case, args.backend, step, dispatch)
    return dict(trace=str(trace), kernels=count, profile_csv=str(output), triton_csv=str(triton_csv),
                dispatch=dispatch,
                target_implementations=sorted({row["implementation"] for row in targets}),
                target_status=status, target_reason=reason)
