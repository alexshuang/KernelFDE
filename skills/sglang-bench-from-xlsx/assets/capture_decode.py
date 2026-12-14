"""Capture the first Triton decode attention call in the benchmark's profile window."""

import argparse
from functools import wraps
from importlib import import_module
import inspect
import os
from pathlib import Path
import sys
from tempfile import mkdtemp


KERNEL_MODULE = "sglang.kernels.ops.attention.decode_attention"
DUMP_GLOB = "decode_attention_fwd-*.pt"


class CaptureError(Exception):
    pass


def profile_geometry(arguments):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-stage", required=True)
    parser.add_argument("--profile-start-step", type=int, required=True)
    parser.add_argument("--profile-steps", type=int, required=True)
    config, _ = parser.parse_known_args(arguments)
    if not config.profile or config.profile_stage != "decode" or config.profile_steps != 1:
        raise CaptureError("Enable a one-step decode profile for TritonX capture.")
    if config.batch_size < 1 or config.input_len < 1:
        raise CaptureError("Decode capture requires positive batch size and input length.")
    if not 0 <= config.profile_start_step < config.output_len - 1:
        raise CaptureError("The profile start step exceeds the available decode steps.")
    kv_length = config.input_len + config.profile_start_step + 1
    return config.batch_size, config.profile_start_step, kv_length


def dump_input_directory():
    dump_root = os.environ.get("TRITON_DUMP_DIR", "").strip()
    if not dump_root:
        raise CaptureError("Set TRITON_DUMP_DIR to the capture output directory.")
    root = Path(dump_root).expanduser().resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="decode-", dir=root))
    except OSError as exc:
        raise CaptureError(f"Could not create a capture directory under {root} ({exc}).") from exc
    os.environ["TRITON_DUMP_DIR"] = str(run_dir)
    return run_dir / "inputs"


def load_dump_inputs():
    try:
        triton = import_module("triton")
        original_jit = triton.jit
        try:
            dump_inputs = import_module("tritonx").dump_inputs
        finally:
            # TritonX can replace triton.jit globally. Capture only needs its dump decorator.
            triton.jit = original_jit
        if "compress_all" not in inspect.signature(dump_inputs).parameters:
            raise TypeError("TritonX dump_inputs does not support compress_all")
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise CaptureError(f"Install the compatible TritonX source beside SGLang ({exc}).") from exc
    return dump_inputs


def verify_geometry(arguments, batch, expected_kv):
    q = arguments["q"]
    if not q.shape or q.shape[0] != batch:
        raise CaptureError(f"Expected batch {batch}, got Q shape {tuple(q.shape)}.")
    indptr = arguments["kv_indptr"]
    if indptr.ndim != 1 or indptr.numel() < batch + 1:
        raise CaptureError(f"Invalid KV indptr shape {tuple(indptr.shape)} for batch {batch}.")
    offsets = indptr[: batch + 1].detach().cpu().tolist()
    lengths = {end - start for start, end in zip(offsets, offsets[1:])}
    if offsets[0] != 0 or lengths != {expected_kv}:
        raise CaptureError(
            f"Expected live KV length {expected_kv} for every request, got {sorted(lengths)} "
            f"with initial offset {offsets[0]}."
        )


def capture(cli_main, bench, kernel, dump_inputs, directory, batch, step, expected_kv):
    start_profile = getattr(bench, "start_profile", None)
    stop_profile = getattr(bench, "stop_profile", None)
    decode = getattr(kernel, "decode_attention_fwd", None)
    if not all(callable(function) for function in (start_profile, stop_profile, decode)):
        raise CaptureError("Installed SGLang lacks the required decode and profiler hooks.")
    signature = inspect.signature(decode)
    if not {"q", "k_buffer", "v_buffer", "kv_indptr"} <= signature.parameters.keys():
        raise CaptureError("Installed SGLang has an unsupported decode_attention_fwd signature.")

    dump_decode = dump_inputs(decode, compress_all=False)
    is_profiling = False
    artifact = None

    @wraps(start_profile)
    def start(*args, **kwargs):
        nonlocal is_profiling
        profiler = start_profile(*args, **kwargs)
        is_profiling = True
        return profiler

    @wraps(stop_profile)
    def stop(*args, **kwargs):
        nonlocal is_profiling
        is_profiling = False
        return stop_profile(*args, **kwargs)

    @wraps(decode)
    def decode_once(*args, **kwargs):
        nonlocal artifact
        if not is_profiling or artifact is not None:
            return decode(*args, **kwargs)
        arguments = signature.bind(*args, **kwargs).arguments
        verify_geometry(arguments, batch, expected_kv)
        print(f"Decode step {step}, batch {batch}, live KV length {expected_kv}", flush=True)
        for name, parameter in (("Q", "q"), ("K", "k_buffer"), ("V", "v_buffer")):
            tensor = arguments[parameter]
            print(f"{name} shape {tuple(tensor.shape)} dtype {tensor.dtype} stride {tensor.stride()}", flush=True)

        result = dump_decode(*args, **kwargs)
        dumps = [path for path in directory.glob(DUMP_GLOB) if path.is_file() and path.stat().st_size]
        if len(dumps) != 1:
            raise CaptureError(f"Expected one newly written {DUMP_GLOB} in {directory}, found {len(dumps)}.")
        artifact = dumps[0]
        return result

    bench.start_profile = start
    bench.stop_profile = stop
    kernel.decode_attention_fwd = decode_once
    try:
        cli_main()
    finally:
        kernel.decode_attention_fwd = decode
        bench.start_profile = start_profile
        bench.stop_profile = stop_profile
    if artifact is None:
        raise CaptureError("Triton decode_attention_fwd was not called in the requested profile window.")
    return artifact


def main(argv):
    if not argv:
        raise CaptureError("Pass the selected SGLang benchmark module and its command-line arguments.")
    module_name, *arguments = argv
    batch, step, expected_kv = profile_geometry(arguments)
    try:
        cli_main = import_module(module_name).cli_main
        kernel = import_module(KERNEL_MODULE)
    except (ImportError, AttributeError) as exc:
        raise CaptureError(f"Capture requires a modern SGLang one_batch CLI with Triton decode ({exc}).") from exc

    bench = inspect.getmodule(cli_main)
    if bench is None:
        raise CaptureError("Could not identify the module that implements the SGLang benchmark CLI.")
    dump_inputs = load_dump_inputs()
    directory = dump_input_directory()
    original_argv = sys.argv
    try:
        sys.argv = [module_name, *arguments]
        artifact = capture(cli_main, bench, kernel, dump_inputs, directory, batch, step, expected_kv)
    finally:
        sys.argv = original_argv
    print(f"Captured TritonX input dump {artifact}", flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except CaptureError as error:
        raise SystemExit(f"Capture failed: {error}") from None
