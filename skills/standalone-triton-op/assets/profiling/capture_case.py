"""Capture one bench case in the isolated dump directory supplied by the builder."""

import inspect
import os
import re
import sys
from importlib import import_module
from pathlib import Path

from inspect_kernel_inputs import read_pt


def _arguments(bench, case_name):
    build = getattr(bench, "profile_inputs", None) or bench.make_inputs
    inputs = build(bench.CASES[case_name])
    if isinstance(inputs, dict):
        return (), inputs
    if (isinstance(inputs, tuple) and len(inputs) == 2
            and isinstance(inputs[0], (tuple, list)) and isinstance(inputs[1], dict)):
        return inputs
    raise TypeError("The bench input builder must return a kwargs dict or (args, kwargs)")


def _check_input(name, value, recorded, torch):
    if isinstance(value, torch.Tensor):
        # TritonX reconstructs floating tensors with a contiguous layout.
        expected = {"kind": "tensor", "shape": list(value.shape), "stride": list(value.stride()),
                    "dtype": str(value.dtype).removeprefix("torch.")}
        if not isinstance(recorded, dict) or any(recorded.get(k) != v for k, v in expected.items()):
            raise ValueError(f"TritonX did not preserve the shape, dtype or stride of {name}")
    elif isinstance(value, dict) and isinstance(recorded, dict) and value.keys() == recorded.keys():
        for key, item in value.items():
            _check_input(f"{name}.{key}", item, recorded[key], torch)
    elif isinstance(value, (list, tuple)) and isinstance(recorded, list) and len(value) == len(recorded):
        for index, item in enumerate(value):
            _check_input(f"{name}[{index}]", item, recorded[index], torch)
    elif isinstance(value, str):
        raise ValueError(f"TritonX replay interprets the string argument {name} as a tensor")
    elif type(value) is not type(recorded) or value != recorded:
        raise ValueError(f"Captured PT does not match the selected case at {name}")


def _single_pt(directory, entry):
    files = list(directory.glob("*.pt"))
    if len(files) != 1 or not re.fullmatch(rf"{re.escape(entry)}-[0-9a-fA-F]+\.pt", files[0].name):
        raise ValueError(f"Expected exactly one {entry}-<hash>.pt in {directory}")
    return files[0]


def _capture(target, stem, case_name, dump_inputs):
    # replay_inputs calls target(**inputs), including defaults saved by dump_inputs.
    signature = inspect.signature(target)
    if any(p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) or p.name == "dump"
           for p in signature.parameters.values()):
        raise TypeError(f"{target.__name__} needs explicit keyword-compatible parameters for TritonX replay")
    args, kwargs = _arguments(import_module(f"bench_{stem}"), case_name)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()

    # Keep integer and mask tensors in a form inspect_kernel_inputs can read.
    dump_inputs(target, compress_all=False)(*args, **kwargs)
    return bound.arguments


def run(workspace, stem, entry, case_name, verify_replay=False):
    dump_root = Path(os.environ["TRITON_DUMP_DIR"])
    directory = dump_root / "inputs"
    if not dump_root.is_absolute():
        raise ValueError("TRITON_DUMP_DIR must be an absolute path")
    if verify_replay:
        _single_pt(directory, entry)
    elif any(directory.glob("*.pt")):
        raise ValueError(f"Refusing to capture into {directory} with existing input PTs")

    sys.path.insert(0, workspace)
    import tritonx
    import torch

    target = getattr(import_module(f"tune_{stem}"), entry)
    if getattr(target, "__decorator_name__", None) == "dump_inputs":
        target = target.__wrapped__

    if verify_replay:
        tritonx.replay_inputs(target).replay_all()
    else:
        arguments = _capture(target, stem, case_name, tritonx.dump_inputs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if not verify_replay:
        function, recorded, _ = read_pt(_single_pt(directory, entry), metadata_only=True)
        if function != entry:
            raise ValueError(f"Captured PT records {function!r}, expected {entry!r}")
        _check_input(entry, arguments, recorded, torch)


if __name__ == "__main__":
    # The case name is an opaque bench key, even when it starts with a dash.
    verify = sys.argv[5:] == ["--verify-replay"]
    if len(sys.argv) != 5 and not verify:
        raise SystemExit("Usage: capture_case.py WORKSPACE STEM ENTRY CASE [--verify-replay]")
    run(*sys.argv[1:5], verify_replay=verify)
