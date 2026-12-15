"""Check deployed decode inference on every row, outside graph timing."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
from importlib import import_module
import json
import sys
from types import ModuleType
from unittest.mock import patch


def load_module(directory, stem, namespace):
    """Keep each copy's relative imports, config cache and JIT globals separate."""
    name = f"_deploy_{namespace}"
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
    return import_module(f"{name}.{stem}")


def make_inputs(bench, name, spec, device):
    case = bench.CASES[name]
    effective = json.loads(json.dumps(asdict(case)))
    if effective["sm_scale"] is None:
        effective["sm_scale"] = effective["Lk"] ** -0.5
    for field in ("context", "kv_splits"):
        values = effective[field]
        if isinstance(values, list) and len(set(values)) == 1:
            effective[field] = values[0]
    if effective != spec:
        raise ValueError(f"Packaged CASES differs from deployment input {name}")
    inputs = bench.make_inputs(case, device=device, seed=0)
    lengths = inputs["kv_indptr"].diff().tolist()
    expected = spec["context"]
    if isinstance(expected, int):
        expected = [expected] * spec["batch"]
    splits = spec["kv_splits"]
    if isinstance(splits, int):
        splits = [splits] * spec["batch"]
    if (inputs["q"].shape[0] != spec["batch"] or lengths != expected
            or inputs["num_kv_splits"].tolist() != splits):
        raise ValueError(f"Benchmark did not construct the expected workload for {name}")
    return inputs


def verify_pages(inputs):
    """The optimized page-64 path reads from only the first slot of each tile."""
    ptr = inputs["kv_indptr"].tolist()
    slots = inputs["kv_indices"].tolist()
    splits = inputs["num_kv_splits"].tolist()
    pages = min(inputs["k_buffer"].shape[0], inputs["v_buffer"].shape[0])
    if (inputs["page_size"] != 64 or inputs["max_kv_splits"] != 1
            or splits != [1] * (len(ptr) - 1) or ptr[0] != 0 or ptr[-1] != len(slots)):
        raise ValueError("Invalid single-split CSR")
    for start, end in zip(ptr, ptr[1:]):
        if not 0 <= start <= end <= len(slots):
            raise ValueError("Invalid page bounds")
        for index in range(start, end, 64):
            first = slots[index]
            count = min(64, end - index)
            if (first < 0 or first % 64 or first // 64 >= pages
                    or slots[index:index + count] != list(range(first, first + count))):
                raise ValueError("Trusted launch requires aligned, contiguous pages")


class ObservedKernel:
    """Observe the actual kernel launch, not just a successful config lookup."""

    def __init__(self, name, kernel, pending, route, inputs):
        self.name, self.kernel = name, kernel
        self.pending, self.route, self.inputs = pending, route, inputs

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            if not self.pending:
                raise ValueError(f"{self.name} launched without a config lookup")
            kernel, key, options = self.pending.pop(0)
            if kernel != self.name or any(kwargs.get(k) != v for k, v in (options or {}).items()):
                raise ValueError(f"Native launch does not match {kernel} config {key}")
            fused = kwargs.get("FUSE_SINGLE_SPLIT", False)
            trusted = (fused and kwargs.get("TRUST_LINEAR_PAGES", False)
                       and kwargs.get("V_FULL_PAGES", False) and kwargs.get("BLOCK_N") == 64)
            if trusted:
                verify_pages(self.inputs)
            result = launch(*args, **kwargs)
            self.route.append({"kernel": kernel, "key": key, "options": options,
                               "block_n": kwargs.get("BLOCK_N"), "fused": fused, "trusted": trusted})
            return result

        return run


def observe(module, entry, inputs):
    """Wrap only inference launches for the check. Restore everything before timing."""
    route, pending = [], []
    lookup = module._get_config

    def record(kernel_name, key):
        config = lookup(kernel_name, key)
        pending.append((kernel_name, key, None if config is None else dict(config)))
        return config

    with ExitStack() as stack:
        stack.enter_context(patch.object(module, "_get_config", record))
        for name, kernel in list(vars(module).items()):
            if "kernel" in name and hasattr(kernel, "__getitem__") and callable(kernel):
                proxy = ObservedKernel(name, kernel, pending, route, inputs)
                stack.enter_context(patch.object(module, name, proxy))
        getattr(module, entry)(**inputs)
    if not route or pending:
        raise ValueError("Incomplete inference launch evidence")
    return route


def check(module, entry, inputs, bench):
    import torch

    # Never let unwritten rows inherit another implementation's correct output.
    inputs["o"].fill_(float("nan"))
    route = observe(module, entry, inputs)
    torch.cuda.synchronize(inputs["q"].device)
    block_n = route[0]["block_n"]
    expected = bench.reference_attention(inputs, sample_count=0, block_n=block_n)
    actual = inputs["o"].float()
    low_precision = (inputs["q"].dtype == torch.bfloat16
                     or str(inputs["k_buffer"].dtype).startswith("torch.float8_"))
    tolerance = 1e-2 if low_precision else 5e-3
    if not torch.isfinite(actual).all().item():
        raise ValueError("Non-finite inference output")
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance, equal_nan=False)
    return {"correctness": "passed", "rows": actual.shape[0], "route": route,
            "max_abs_error": float((actual - expected).abs().max().item())}
