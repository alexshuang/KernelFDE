"""Measure sustained matrix and vector throughput on the selected accelerator."""

import math
import re
from statistics import median


WARMUP_PASSES = 5
TIMED_PASSES = 20
MATRIX_SIZES = (4096, 8192)


class UnsupportedError(RuntimeError):
    """The device or runtime lacks a requested arithmetic path."""


def median_ms(launch):
    """Time just the launches on the current stream, excluding JIT and setup."""
    import torch

    for _ in range(WARMUP_PASSES):
        launch()
    torch.cuda.synchronize()
    timers = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(TIMED_PASSES)]
    for start, stop in timers:
        start.record()
        launch()
        stop.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(stop) for start, stop in timers]
    if any(not math.isfinite(ms) or ms <= 0 for ms in samples):
        raise ValueError("Expected positive finite GPU event durations")
    return median(samples)


def _throughput(launch, flops, **details):
    ms = median_ms(launch)
    return {
        "tflops": flops / (ms * 1e9),
        "duration_ms": ms,
        "flops_per_pass": flops,
        "method": "median_gpu_events",
        "warmup_passes": WARMUP_PASSES,
        "timed_passes": TIMED_PASSES,
        **details,
    }


def _matmul(n, dtype, fp8):
    import torch

    def operand():
        # FP8 random generation is not generally available. Cast before timing.
        return torch.randn((n, n), device="cuda", dtype=torch.float16).to(dtype)

    a, b = operand(), operand().t()
    output_dtype = torch.bfloat16 if fp8 else dtype
    out = torch.empty((n, n), device="cuda", dtype=output_dtype)
    if fp8:
        scale = torch.ones(1, dtype=torch.float32, device="cuda")

        def launch():
            torch._scaled_mm(a, b, scale_a=scale, scale_b=scale, out_dtype=output_dtype, out=out)
    else:
        def launch():
            torch.mm(a, b, out=out)

    return _throughput(launch, 2 * n**3, operation="torch._scaled_mm" if fp8 else "torch.mm",
                       input_dtype=str(dtype), output_dtype=str(output_dtype), m=n, n=n, k=n)


def _unsupported(error):
    """Recognize missing backend support without masking OOM or timing errors."""
    if isinstance(error, (NotImplementedError, UnsupportedError)):
        return True
    if not isinstance(error, RuntimeError):
        return False
    message = str(error).lower()
    if any(marker in message for marker in ("not implemented", "not supported", "unsupported",
                                           "only supported", "not_support", "does not support",
                                           "only supports")):
        return True
    # Torch releases differ in the wording of _scaled_mm capability checks.
    # A generic "requires" can also describe malformed shapes or strides.
    return bool(re.search(r"requires\b.*(?:compute capability|cuda (?:device|\d)|\bsm[_\d >]|"
                          r"gfx\d|rocm|mi\d{3}|e4m3|fnuz)", message))


def _matrix_peak(kind):
    import torch

    types = {
        "bf16_matmul": ("bfloat16",),
        "fp16_matmul": ("float16",),
        "fp8_matmul": ("float8_e4m3fn", "float8_e4m3fnuz"),
    }
    fp8 = kind == "fp8_matmul"
    if kind == "bf16_matmul":
        supported = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(supported):
            try:
                native = supported(including_emulation=False)
            except TypeError:  # Older Torch releases do not expose this keyword.
                native = supported()
            if not native:
                raise UnsupportedError("PyTorch reports no native BF16 support")
    if fp8 and not callable(getattr(torch, "_scaled_mm", None)):
        raise UnsupportedError("PyTorch does not provide FP8 torch._scaled_mm")

    samples, failures = [], []
    for n in MATRIX_SIZES:
        for name in types[kind]:
            try:
                dtype = getattr(torch, name, None)
                if dtype is None:
                    raise UnsupportedError(f"torch.{name} unavailable")
                samples.append(_matmul(n, dtype, fp8))
                break
            except (RuntimeError, ValueError, MemoryError) as error:
                # Do not retain exception tracebacks with live GPU tensors.
                failures.append({"n": n, "input_dtype": f"torch.{name}",
                                 "status": "unsupported" if _unsupported(error) else "failed",
                                 "reason": f"{type(error).__name__}: {error}"})
    if samples:
        best = max(samples, key=lambda result: result["tflops"])
        if failures:
            best["failed_attempts"] = failures
        return best
    reason = " / ".join(f"{row['input_dtype']} n={row['n']}: {row['reason']}" for row in failures)
    if any(row["status"] == "failed" for row in failures):
        raise RuntimeError(reason)
    raise UnsupportedError(reason)


def _vector_peak():
    import torch
    import triton
    import triton.language as tl

    if not hasattr(tl, "fma"):
        raise UnsupportedError("Triton lacks tl.fma for the FP32 vector test")

    @triton.jit
    def _vector_fma(source, target, BLOCK: tl.constexpr, LOOPS: tl.constexpr, UNROLL: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        # Independent chains per lane. The multiplier bounds the recurrence
        # and the final stores keep every FMA live.
        seed = tl.load(source + offsets)
        factor = tl.full((BLOCK,), 0.9999, tl.float32)
        value = seed
        for i in range(LOOPS):
            for j in tl.static_range(UNROLL):
                value = tl.fma(value, factor, seed)
        tl.store(target + offsets, value)

    block, loops, unroll, warps = 2048, 64, 16, 4
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    grid = (properties.multi_processor_count * 32,)
    elements = grid[0] * block
    source = torch.rand(elements, device="cuda", dtype=torch.float32)
    target = torch.empty_like(source)

    def launch():
        _vector_fma[grid](source, target, block, loops, unroll, num_warps=warps)

    return _throughput(launch, 2 * elements * loops * unroll, operation="tl.fma",
                       input_dtype="torch.float32", output_dtype="torch.float32",
                       elements=elements, fmas_per_element=loops * unroll,
                       block_elements=block, num_warps=warps)


def measure(kind: str) -> dict:
    """Measure one arithmetic path on the device already selected by the caller."""
    if kind == "fp32_vector":
        return _vector_peak()
    if kind not in ("bf16_matmul", "fp16_matmul", "fp8_matmul"):
        raise ValueError(f"Unknown compute benchmark: {kind}")
    return _matrix_peak(kind)
