"""Capture explicitly selected inputs in the measured one_batch forwards."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from importlib import import_module
import inspect
import os
from pathlib import Path
from tempfile import mkdtemp


NATIVE_TRITON_GQA = {
    "prefill": "sglang.kernels.ops.attention.extend_attention:extend_attention_fwd",
    "decode": "sglang.kernels.ops.attention.decode_attention:decode_attention_fwd",
}


class CaptureError(Exception):
    pass


def capture_geometry(arguments, stage):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-stage", required=True)
    config, _ = parser.parse_known_args(arguments)
    if not config.profile or config.profile_stage not in (stage, "all"):
        raise CaptureError(f"Enable {stage} profiling for the measured TritonX capture.")
    if min(config.batch_size, config.input_len, config.output_len) < 1:
        raise CaptureError("TritonX capture requires positive batch size and sequence lengths.")
    if stage == "decode" and config.output_len < 2:
        raise CaptureError("Decode capture requires at least one forward after prefill.")
    return config.batch_size, config.input_len


def create_capture_directory(stage):
    dump_root = os.environ.get("TRITON_DUMP_DIR", "").strip()
    if not dump_root:
        raise CaptureError("Set TRITON_DUMP_DIR to the capture output directory.")
    root = Path(dump_root).expanduser().resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"{stage}-", dir=root))
    except OSError as exc:
        raise CaptureError(f"Could not create a capture directory under {root} ({exc}).") from exc
    return run_dir


def load_dump_inputs():
    try:
        triton = import_module("triton")
        original_jit = triton.jit
        try:
            dump_inputs = import_module("tritonx").dump_inputs
        finally:
            # TritonX may decorate triton.jit at import time. Capture only needs dump_inputs.
            triton.jit = original_jit
    except (ImportError, AttributeError) as exc:
        raise CaptureError(f"Install compatible TritonX source in the SGLang environment ({exc}).") from exc
    return dump_inputs


def resolve_target(spec):
    module_name, separator, symbol = spec.partition(":")
    if not separator or not module_name or not symbol.isidentifier():
        raise CaptureError(f"Invalid capture target {spec!r}. Use module:function.")
    try:
        module = import_module(module_name)
        function = getattr(module, symbol)
        signature = inspect.signature(function)
        name = function.__name__
        dump_name = function.__qualname__ if name == "forward" else name
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise CaptureError(f"Cannot load capture target {spec} ({exc}).") from exc
    return module, symbol, function, signature, dump_name


def read_indptr(indptr, batch, label):
    if indptr.ndim != 1 or indptr.numel() < batch + 1:
        raise CaptureError(f"Invalid {label} indptr shape {tuple(indptr.shape)} for batch {batch}.")
    offsets = indptr[: batch + 1].detach().cpu().tolist()
    if offsets[0] != 0:
        raise CaptureError(f"Expected a zero initial {label} indptr offset, got {offsets[0]}.")
    return offsets


def verify_decode(arguments, batch, expected_kv):
    q = arguments["q"]
    if not q.shape or q.shape[0] != batch:
        raise CaptureError(f"Expected batch {batch}, got Q shape {tuple(q.shape)}.")
    offsets = read_indptr(arguments["kv_indptr"], batch, "KV")
    lengths = {end - start for start, end in zip(offsets, offsets[1:])}
    if lengths != {expected_kv}:
        raise CaptureError(f"Expected live KV length {expected_kv} for every request, got {sorted(lengths)}.")


def verify_prefill(arguments, query_name):
    q = arguments[query_name]
    indptr = arguments["qo_indptr"]
    active_requests = indptr.numel() - 1
    if active_requests < 1:
        raise CaptureError("Prefill query indptr contains no active requests.")
    offsets = read_indptr(indptr, active_requests, "query")
    lengths = tuple(end - start for start, end in zip(offsets, offsets[1:]))
    if not q.shape or q.shape[0] != offsets[-1] or any(length < 0 for length in lengths):
        raise CaptureError(f"Prefill Q shape {tuple(q.shape)} does not match query offsets {offsets}.")
    return lengths


def tensor_geometry(arguments, parameters):
    geometry = []
    for label, parameter in parameters:
        tensor = arguments.get(parameter)
        if tensor is not None:
            geometry.append((label, tuple(tensor.shape), str(tensor.dtype), tuple(tensor.stride())))
    return tuple(geometry)


def print_tensor_geometry(geometry):
    for label, shape, dtype, strides in geometry:
        print(f"{label} shape {shape} dtype {dtype} stride {strides}", flush=True)


class TargetCapture:
    def __init__(self, selection, stage, batch, input_len):
        self.spec = selection["target"]
        self.sampling = selection["sampling"]
        if self.sampling not in ("all", "power_of_2"):
            raise CaptureError(f"Invalid sampling for {self.spec}. Use all or power_of_2.")
        if self.sampling == "power_of_2" and stage != "decode":
            raise CaptureError(f"Power-of-two sampling for {self.spec} requires a decode capture.")
        self.module, self.symbol, self.function, self.signature, self.dump_name = resolve_target(self.spec)
        self.original = self.function
        if getattr(self.original, "__decorator_name__", None) == "dump_inputs":
            @wraps(self.original)
            def without_existing_dump(*args, **kwargs):
                kwargs["dump"] = False
                return self.original(*args, **kwargs)

            self.function = without_existing_dump
        self.stage = stage
        self.batch = batch
        self.input_len = input_len
        self.last_step = 0
        self.sampled_calls = 0
        self.existing_dumps = set()
        self.prefill_geometries = set()

        # A consumer alias can refer to the same native function without sharing its name.
        actual_source = f"{self.function.__module__}:{self.function.__name__}"
        known_target = NATIVE_TRITON_GQA[stage]
        self.native_attention = known_target in (self.spec, actual_source)
        if self.native_attention:
            required = {"q", "kv_indptr"} if stage == "decode" else {"q_extend", "qo_indptr"}
            if not required <= self.signature.parameters.keys():
                raise CaptureError(f"Installed SGLang has an unsupported signature for {self.spec}.")

    def configure(self, dump_inputs, run_dir, disambiguate):
        self.dump = (
            dump_inputs(self.function, sampling="power_of_2")
            if self.sampling == "power_of_2" else dump_inputs(self.function)
        )
        self.dump_root = str(run_dir / disambiguate if disambiguate else run_dir)
        print(f"TritonX capture {self.spec} ({self.sampling}) under {self.dump_root}", flush=True)
        if self.function is not self.original:
            print(f"Bypassing existing TritonX dump_inputs wrapper on {self.spec}", flush=True)

    def report_sample(self, args, kwargs, step):
        if not self.native_attention and self.sampled_calls > 1:
            return
        arguments = self.signature.bind(*args, **kwargs).arguments
        if self.native_attention and self.stage == "decode":
            expected_kv = self.input_len + step
            verify_decode(arguments, self.batch, expected_kv)
            print(f"Sampled decode step {step - 1}, batch {self.batch}, live KV length {expected_kv}", flush=True)
            geometry = tensor_geometry(arguments, (("Q", "q"), ("K", "k_buffer"), ("V", "v_buffer")))
        elif self.native_attention:
            lengths = verify_prefill(arguments, "q_extend")
            geometry = tensor_geometry(arguments, (
                ("Q", "q_extend"), ("K", "k_extend"), ("V", "v_extend"),
                ("K cache", "k_buffer"), ("V cache", "v_buffer"),
            ))
            if (lengths, geometry) in self.prefill_geometries:
                return
            self.prefill_geometries.add((lengths, geometry))
            print(f"Sampled prefill {sum(lengths)} query tokens, {len(lengths)} active requests", flush=True)
        else:
            tensor_parameters = (
                (name, name) for name, value in arguments.items()
                if hasattr(value, "shape") and hasattr(value, "dtype") and callable(getattr(value, "stride", None))
            )
            geometry = tensor_geometry(arguments, tensor_parameters)
            print(f"Sampled {self.stage} inputs for {self.spec}", flush=True)
        print_tensor_geometry(geometry)

    def capture(self, step, /, *args, **kwargs):
        if self.sampling == "power_of_2" and self.last_step == step:
            return self.function(*args, **kwargs)
        self.last_step = step
        if self.sampling == "all" or (step & (step - 1)) == 0:
            if not self.sampled_calls:
                self.existing_dumps = self.dump_files()
            self.sampled_calls += 1
            self.report_sample(args, kwargs, step)

        # The native sampler must see each eligible decode step, even steps it skips.
        previous_directory = os.environ["TRITON_DUMP_DIR"]
        if previous_directory == self.dump_root:
            return self.dump(*args, **kwargs)
        os.environ["TRITON_DUMP_DIR"] = self.dump_root
        try:
            return self.dump(*args, **kwargs)
        finally:
            os.environ["TRITON_DUMP_DIR"] = previous_directory

    def dump_files(self):
        directory = Path(self.dump_root) / "inputs"
        pattern = f"{self.dump_name}-*.pt"
        return {path for path in directory.glob(pattern) if path.is_file()}

    def report_artifacts(self):
        if not self.sampled_calls:
            raise CaptureError(f"{self.spec} was not called in the measured {self.stage} forwards.")
        directory = Path(self.dump_root) / "inputs"
        dumps = self.dump_files()
        if not dumps or any(path.stat().st_size == 0 for path in dumps):
            raise CaptureError(f"No complete set of TritonX files for {self.spec} was found under {directory}.")
        written = sorted(dumps - self.existing_dumps)
        if self.sampling == "power_of_2" and len(written) > self.sampled_calls:
            raise CaptureError(
                f"TritonX wrote {len(written)} files for {self.spec}, more than {self.sampled_calls} "
                f"selected decode calls, under {directory}. Check for another input dump hook."
            )
        print(
            f"TritonX selected {self.sampled_calls} {self.stage} calls and wrote {len(written)} distinct inputs "
            f"for {self.spec}", flush=True,
        )
        for path in written:
            print(f"Captured TritonX input dump {path}", flush=True)


@contextmanager
def install_capture(bench, stage, arguments, targets):
    if not targets:
        yield
        return
    if stage not in NATIVE_TRITON_GQA:
        raise CaptureError(f"Unknown TritonX capture stage {stage!r}.")
    batch, input_len = capture_geometry(arguments, stage)
    measure = getattr(bench, "latency_test_run_once", None)
    forward_name = "decode" if stage == "decode" else "extend"
    forward = getattr(bench, forward_name, None)
    if not callable(measure) or not callable(forward):
        raise CaptureError(f"Installed SGLang lacks the measured benchmark or {forward_name} hook.")
    measure_signature = inspect.signature(measure)
    if not {"profile", "profile_stage"} <= measure_signature.parameters.keys():
        raise CaptureError("Installed SGLang cannot distinguish the measured benchmark from warmup.")

    captures = [TargetCapture(selection, stage, batch, input_len) for selection in targets]
    if len({(id(capture.module), capture.symbol) for capture in captures}) != len(captures):
        raise CaptureError("Each target lookup alias may be configured once per stage.")
    dump_inputs = load_dump_inputs()
    if any(capture.sampling == "power_of_2" for capture in captures):
        if "sampling" not in inspect.signature(dump_inputs).parameters:
            raise CaptureError("Install TritonX with dump_inputs sampling='power_of_2' support.")
    directory = create_capture_directory(stage)
    names = Counter(capture.dump_name for capture in captures)
    for index, capture in enumerate(captures, start=1):
        subdirectory = f"{index}-{capture.symbol}" if names[capture.dump_name] > 1 else None
        capture.configure(dump_inputs, directory, subdirectory)

    measured_runs = 0
    is_measured = False
    is_forward = False
    decode_number = 0

    @wraps(measure)
    def measured_run(*args, **kwargs):
        nonlocal measured_runs, is_measured
        config = measure_signature.bind(*args, **kwargs)
        config.apply_defaults()
        if not config.arguments["profile"] or config.arguments["profile_stage"] not in (stage, "all"):
            return measure(*args, **kwargs)
        if measured_runs:
            raise CaptureError("TritonX capture requires one measured batch per invocation.")
        measured_runs += 1
        is_measured = True
        try:
            return measure(*args, **kwargs)
        finally:
            is_measured = False

    @wraps(forward)
    def measured_forward(*args, **kwargs):
        nonlocal is_forward, decode_number
        if not is_measured:
            return forward(*args, **kwargs)
        is_forward = True
        if stage == "decode":
            decode_number += 1
        try:
            result = forward(*args, **kwargs)
        finally:
            is_forward = False
        for capture in captures:
            if capture.sampling == "power_of_2" and capture.last_step != decode_number:
                raise CaptureError(f"{capture.spec} was not called in measured decode step {decode_number - 1}.")
        return result

    def wrap_target(capture):
        @wraps(capture.function)
        def run(*args, **kwargs):
            if not is_forward:
                return capture.function(*args, **kwargs)
            return capture.capture(decode_number, *args, **kwargs)

        return run

    with ExitStack() as restore:
        restore.callback(setattr, bench, "latency_test_run_once", measure)
        bench.latency_test_run_once = measured_run
        restore.callback(setattr, bench, forward_name, forward)
        setattr(bench, forward_name, measured_forward)
        for capture in captures:
            restore.callback(setattr, capture.module, capture.symbol, capture.original)
            setattr(capture.module, capture.symbol, wrap_target(capture))
        yield

    for capture in captures:
        capture.report_artifacts()
