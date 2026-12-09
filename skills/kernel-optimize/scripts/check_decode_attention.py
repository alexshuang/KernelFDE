"""Check a decode round on HCU against its bundled baseline and FP32 reference."""

import argparse
from functools import wraps
import hashlib
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import sys
from types import ModuleType


OUTPUTS = ("o", "attn_logits", "attn_lse")
LENGTHS = (35, 227, 63, 1, 64, 65, 35, 1, 35, 63, 227, 65, 64, 33, 16, 128, 35)
PAGES_PER_ROW = 4
PAGE_SIZE = 64


def _read_pt(workspace):
    manifest = json.loads((workspace / "profile-manifest.json").read_bytes())
    path = workspace / manifest["pt_path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["pt_sha256"]:
        raise ValueError(f"PT digest does not match the manifest in {workspace}")
    return digest


def _load_module(workspace, namespace, name):
    package = ModuleType(namespace)
    package.__path__ = [str(workspace)]
    sys.modules[namespace] = package
    return import_module(f"{namespace}.{name}")


def _edge_page_table(all_scattered):
    lengths = LENGTHS if all_scattered else (0, *LENGTHS[1:])
    indptr, indices = [0], []
    for row, length in enumerate(lengths):
        first = row * PAGES_PER_ROW * PAGE_SIZE
        row_indices = list(range(first, first + length))
        if all_scattered or row % 2:
            if length == 1:
                row_indices[0] += 1
            elif length > 1:
                row_indices[0], row_indices[1] = row_indices[1], row_indices[0]
        indices.extend(row_indices)
        indptr.append(len(indices))
    return lengths, indptr, indices


def _edge_inputs(original, all_scattered):
    import torch

    lengths, indptr, indices = _edge_page_table(all_scattered)
    batch = len(lengths)
    pages = batch * PAGES_PER_ROW
    device = original["q"].device
    page_indices = torch.tensor(indices, device=device, dtype=torch.int64)
    used = torch.zeros(pages * PAGE_SIZE, device=device, dtype=torch.bool)
    used[page_indices] = True
    padded = ~used.reshape(pages, 1, PAGE_SIZE, 1)
    generator = torch.Generator(device=device).manual_seed(2307)
    shape = (pages, 8, PAGE_SIZE, 128)
    k = torch.randn(shape, generator=generator, device=device).masked_fill_(padded, float("nan"))
    v = torch.randn(shape, generator=generator, device=device).masked_fill_(padded, float("nan"))
    return {
        **original,
        "q": original["q"][:batch],
        "k_buffer": k.to(original["k_buffer"].dtype),
        "v_buffer": v.transpose(-1, -2).contiguous().to(original["v_buffer"].dtype),
        "kv_indptr": torch.tensor(indptr, device=device, dtype=torch.int32),
        "kv_indices": page_indices,
        "num_kv_splits": torch.ones(batch, device=device, dtype=torch.int32),
        **{name: original[name][:batch] for name in OUTPUTS},
    }


def _compare_case(label, inputs, baseline, candidate, reference_samples):
    import torch

    def run(operator):
        outputs = {name: torch.full_like(inputs[name], 23.0) for name in OUTPUTS}
        operator(**{**inputs, **outputs})
        torch.cuda.synchronize(inputs["q"].device)
        return outputs

    reference = run(baseline)
    actual = run(candidate.decode_attention_fwd)
    active = inputs["kv_indptr"][1:] > inputs["kv_indptr"][:-1]
    for name in OUTPUTS:
        torch.testing.assert_close(actual[name], reference[name], atol=1e-2, rtol=1e-2, equal_nan=True,
                                   msg=lambda message: f"{label} {name}: {message}")
    assert torch.isfinite(actual["o"][active]).all().item(), f"{label}: nonfinite active O"
    assert torch.isnan(actual["o"][~active]).all().item(), f"{label}: empty O must be NaN"
    for name in ("attn_logits", "attn_lse"):
        assert (actual[name][~active] == 23.0).all().item(), f"{label}: empty {name} was written"

    block_n = candidate.selected_grouped_block_n()
    expected = candidate.reference_attention(inputs, sample_count=reference_samples, block_n=block_n)
    mask = active[:len(expected)]
    torch.testing.assert_close(actual["o"][:len(expected)][mask].float(), expected[mask],
                               atol=1e-2, rtol=1e-2)
    print(f"{label}: O, partial and LSE agree with baseline; FP32 reference passed (BLOCK_N={block_n})",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="candidate directory in the same round as baseline")
    parser.add_argument("--recorded-reference-samples", type=int, default=8, help="0 checks every recorded row")
    args = parser.parse_args()
    if args.recorded_reference_samples < 0:
        parser.error("--recorded-reference-samples must be nonnegative")

    candidate_dir = args.candidate.resolve()
    baseline_dir = candidate_dir.parent.parent / "baseline"
    pt_digest = _read_pt(candidate_dir)
    if pt_digest != _read_pt(baseline_dir):
        raise ValueError("The candidate and baseline select different recorded inputs")

    os.environ.setdefault("SGLANG_KV_LAYOUT_HCU_FA", "true")
    os.environ["TRITON_DUMP_DIR"] = str(candidate_dir)
    import torch
    import tritonx

    baseline = _load_module(baseline_dir, "_kernelfde_baseline", "decode_attention").decode_attention_fwd
    candidate = _load_module(candidate_dir, "_kernelfde_candidate", "tune_decode_attention")
    target = candidate.decode_attention_fwd
    signature = inspect.signature(target)
    checked = 0

    @wraps(target)
    def check_replay(*positional, **named):
        nonlocal checked
        bound = signature.bind(*positional, **named)
        bound.apply_defaults()
        with torch.no_grad():
            _compare_case("recorded PT", bound.arguments, baseline, candidate, args.recorded_reference_samples)
            # Keep the optional fixed-profile winner visible before exercising other shapes.
            winner = getattr(candidate._fwd_grouped_kernel_stage1, "best_config", None)
            print(f"recorded PT tuned configuration: {winner}", flush=True)
            for label, all_scattered in (("mixed pages and empty rows", False), ("all scattered pages", True)):
                _compare_case(label, _edge_inputs(bound.arguments, all_scattered), baseline, candidate, 0)
        checked += 1

    tritonx.replay_inputs(check_replay).replay_all()
    if checked != 1:
        raise RuntimeError(f"Expected one selected PT replay, got {checked}")
    print(f"Validation passed for PT {pt_digest}", flush=True)


if __name__ == "__main__":
    main()
