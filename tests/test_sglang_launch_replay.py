"""Host-launch replay and independent evidence checks, no GPU needed."""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx"
with patch.object(sys, "path", [str(ROOT / "assets"), str(ROOT / "scripts"), *sys.path]):
    import module_replay as replay
    import verify_module

SINGLE = "fused_gather_attn_decode_dsv4"
DUAL = SINGLE + "_dual_scope"
LOW = DUAL + "_low_overhead"


def evidence(host, kernels):
    return dict(case_id="c", round=0, substep=0, native_sha256="source", backend="dsv4",
                target=f"launch_fixture:{host}", host_function=host, kernels=kernels,
                kernels_verified=True)


def save_layout(pt, record, **layout):
    data = dict(record, file=pt.name, format=1, pt_sha256=replay.file_digest(pt), **layout)
    sidecar = replay.layout_path(pt)
    sidecar.parent.mkdir(exist_ok=True)
    sidecar.write_text(json.dumps(dict(data, layout_sha256=replay.digest(data))), encoding="utf-8")
    return dict(data, path=str(pt))


class LaunchEvidenceTests(unittest.TestCase):
    def test_cached_file_preserves_first_owner_and_separate_replay_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            script = run / "decode.sh"
            source = dict(class_name="V4", module="v4", sha256="source", forward_line=1)
            case = dict(id="c", native=dict(source=source), default_backend="dsv4")
            result = dict(id="c", backend="dsv4", status="EXECUTED", capture="VERIFIED",
                          profile="OFF", measured_forwards=1, sample_count=1,
                          runtime=dict(native=source, backend="dsv4", layer_count=1))
            plan = dict(requested_backend=None, cases=[result], groups=[dict(cases=[result])])
            script.with_suffix(".json").write_text(json.dumps(dict(cases=[case])), encoding="utf-8")
            (run / "result.json").write_text(json.dumps(plan), encoding="utf-8")
            fw = dict(id="c", measure=True, backend="dsv4")
            (run / "forwards.jsonl").write_text(json.dumps(fw), encoding="utf-8")
            pt = run / "inputs" / (LOW + "-signature.pt")
            pt.parent.mkdir()
            pt.write_bytes(b"test")
            rec = dict(evidence(LOW, ["split"]), case_id="first")
            original = save_layout(pt, rec, tensors={}, arguments_sha256="args")
            saved = replay.metadata(pt)
            sample = dict(original, case_id="c", new=False, sample_case_id="first",
                          layout_sha256=replay.digest(saved), replay_match=True, replay_reason="")

            def verify(record):
                (run / "captures.jsonl").write_text(json.dumps(record), encoding="utf-8")
                return verify_module.verify_run(run, script, NS(replay=True), None)["c"]

            with patch.object(verify_module.subprocess, "run") as call:
                self.assertEqual(verify(sample)["replay"], "VERIFIED")
                with self.assertRaisesRegex(ValueError, "inconsistent native"):
                    verify(dict(sample, new=True))
                self.assertEqual(call.call_count, 1)
                call.reset_mock()
                changed = dict(sample, tensors={"idx": {"sha256": "changed"}})
                with self.assertRaisesRegex(ValueError, "inconsistent native"):
                    verify(changed)
                changed.update(replay_match=False, replay_reason=replay.sample_difference(saved, changed))
                row = verify(changed)
                self.assertEqual(row["capture"], "REUSED_UNVERIFIED")
                self.assertEqual(row["replay"], "UNVERIFIED")
                call.assert_not_called()

    def test_launch_names_status_and_order_are_required(self):
        record = evidence(DUAL, ["split", "combine", "combine"])
        replay.validate_launch_record(record)
        for bad in (dict(kernels=[]), dict(kernels="name"), dict(kernels=["ok", ""]),
                    dict(host_function=SINGLE), dict(kernels_verified=1),
                    dict(kernels_verified=False), dict(target="host")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.validate_launch_record(dict(record, **bad))

    def test_verify_preserves_incomplete_capture_even_after_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            script = run / "decode.sh"
            native = dict(class_name="V4", module="v4", sha256="source", forward_line=1)
            case = dict(id="c", native=dict(source=native), default_backend="dsv4")
            result = dict(id="c", backend="dsv4", status="EXECUTED", capture="VERIFIED",
                          profile="OFF", measured_forwards=2, sample_count=2,
                          runtime=dict(native=native, backend="dsv4", layer_count=1))
            plan = dict(requested_backend=None, cases=[result], groups=[dict(cases=[result])])
            script.with_suffix(".json").write_text(json.dumps(dict(cases=[case])), encoding="utf-8")
            (run / "result.json").write_text(json.dumps(plan), encoding="utf-8")
            fw = dict(id="c", measure=True, backend="dsv4")
            (run / "forwards.jsonl").write_text((json.dumps(fw) + "\n") * 2, encoding="utf-8")
            pt = run / "inputs" / (LOW + "-hash.pt")
            pt.parent.mkdir()
            pt.write_bytes(b"test")
            rec = dict(evidence(LOW, ["split"]), kernels_verified=False,
                       kernel_verification_reason="partial hook coverage")
            sample = save_layout(pt, rec, tensors={}, arguments_sha256="args")
            args = NS(replay=True)

            def validate(reused):
                path = run / "captures.jsonl"
                path.write_text(json.dumps(sample) + "\n" + json.dumps(reused), encoding="utf-8")
                return verify_module.verify_run(run, script, args, None)["c"]

            with patch.object(verify_module.subprocess, "run") as call:
                reused = dict(sample, round=1, new=False)
                row = validate(reused)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(row["replay"], "VERIFIED")
                self.assertFalse(row["kernels_verified"])
                self.assertEqual(row["kernel_verification_reason"], rec["kernel_verification_reason"])
                with self.assertRaisesRegex(ValueError, "evidence mismatch"):
                    validate(dict(reused, kernels=["combine", "split"]))
                with self.assertRaisesRegex(ValueError, "evidence mismatch"):
                    validate(dict(reused, kernels_verified=True))

    def test_direct_launch_sequence_filters_other_hosts_and_keeps_duplicates(self):
        probe = NS(limitations=[], untracked_launches=0)

        @contextmanager
        def observe(callback):
            probe.callback = callback
            yield probe

        def unrelated():
            probe.callback(sys._getframe(), "nested_host")

        def host():
            def run_splitk_kernel():
                probe.callback(sys._getframe(), "split")
            run_splitk_kernel()
            unrelated()
            for _ in range(2):
                probe.callback(sys._getframe(), "combine")

        def run(rec):
            report = {}
            with replay._observe_replay(host, rec, report):
                host()
            return report

        with patch.dict(sys.modules, module_launch=NS(LaunchProbe=observe)):
            record = evidence(DUAL, ["split", "combine", "combine"])
            self.assertTrue(run(record)["replay_kernels_verified"])
            wrong = dict(record, kernels=["combine", "split", "combine"])
            with self.assertRaisesRegex(ValueError, "sequence"):
                run(wrong)
            self.assertFalse(run(dict(record, kernels_verified=False))["replay_kernels_verified"])
            probe.untracked_launches = 1
            self.assertFalse(run(wrong)["replay_kernels_verified"])
            probe.untracked_launches = 0
            probe.limitations = ["unobserved callback"]
            self.assertFalse(run(wrong)["replay_kernels_verified"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch is optional")
class LauncherInputs(unittest.TestCase):
    def inputs(self):
        import torch

        def packed(width):
            stride = (width * 584 + 575) // 576 * 576
            data = torch.zeros((3, stride), dtype=torch.uint8).view(torch.float8_e4m3fn)
            return data[1:, :width * 584].view(2, width, 1, 584)

        idx = torch.tensor([[0, -1], [1, 3], [1, -1], [2, 2]], dtype=torch.int32)
        return dict(q=torch.empty(4, 2, 512, dtype=torch.bfloat16),
                    kv_cache_main=packed(256), block_size_main=256, indices_main=idx,
                    kv_cache_extra=packed(2), block_size_extra=2, indices_extra=idx.clone(),
                    topk_length_main=torch.tensor([1, 2]), topk_length_extra=torch.tensor([1, 2]),
                    s_q=2, sm_scale=0.125, attn_sink=None)

    def test_three_host_signatures_and_invalid_layouts(self):
        import torch
        args = self.inputs()
        replay.validate_indices(args, host_function=LOW)
        replay.validate_indices(dict(args, force_no_splitk=True), host_function=DUAL)
        single = {k.removesuffix("_main"): v for k, v in args.items() if not k.endswith("_extra")}
        replay.validate_indices(single, host_function=SINGLE)
        for bad in (dict(q=args["q"].unsqueeze(1)), dict(s_q=0), dict(s_q=3),
                    dict(force_no_splitk=123), dict(indices_main=args["indices_main"].float()),
                    dict(indices_extra=None), dict(indices_extra=args["indices_extra"].unsqueeze(1)),
                    dict(block_size_main=128), dict(topk_length_extra=torch.tensor([1, 3])),
                    dict(topk_length_main=torch.ones(4, dtype=torch.int32)),
                    dict(kv_cache_extra=args["kv_cache_extra"][:1].expand(2, -1, -1, -1))):
            with self.subTest(field=list(bad)), self.assertRaises(ValueError):
                replay.validate_indices(dict(args, **bad), host_function=DUAL)
        for target, key, payload, slots in ((SINGLE, "indices", single, 512),
                                            (DUAL, "indices_extra", args, 4),
                                            (LOW, "indices_main", args, 512)):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "outside cache"):
                replay.validate_indices(dict(payload, **{key: torch.full((4, 2), slots)}),
                                        host_function=target)

    def test_padded_fp8_pages_reconstructed_and_host_replayed(self):
        import torch
        calls = []
        args = dict(self.inputs(), force_no_splitk=True)

        def host(q, kv_cache_main, indices_main, block_size_main, kv_cache_extra,
                 indices_extra, block_size_extra, sm_scale, topk_length_main=None,
                 topk_length_extra=None, attn_sink=None, s_q=1, force_no_splitk=False):
            for key, cache in (("kv_cache_main", kv_cache_main), ("kv_cache_extra", kv_cache_extra)):
                self.assertEqual(cache.stride(), args[key].stride())
                self.assertEqual(cache.storage_offset(), args[key].storage_offset())
                self.assertEqual(cache.dtype, args[key].dtype)
            self.assertEqual(indices_extra.tolist(), args["indices_extra"].tolist())
            calls.append((s_q, force_no_splitk, sm_scale))

        @contextmanager
        def missing_hook(callback):
            yield NS(limitations=["unsupported runtime"], untracked_launches=0)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, module_launch=NS(LaunchProbe=missing_hook), launch_fixture=NS(**{DUAL: host})
        ):
            pt = Path(tmp) / "inputs" / (DUAL + "-hash.pt")
            pt.parent.mkdir()
            saved = {k: dict(seed=17) if torch.is_tensor(v) and v.is_floating_point() else v
                     for k, v in args.items()}
            torch.save(dict(func_name=DUAL, inputs=saved), pt)
            rec = dict(evidence(DUAL, []), kernels_verified=False, kernel_verification_reason="no hook")
            save_layout(pt, rec, **replay.describe(args))
            self.assertEqual(replay.replay(pt, "cpu", check_only=True), rec["target"])
            self.assertFalse(calls)
            report = {}
            self.assertEqual(replay.replay(pt, "cpu", report=report), rec["target"])
            self.assertEqual(calls, [(2, True, 0.125)])
            self.assertFalse(report["replay_kernels_verified"])
            self.assertFalse(replay.metadata(pt)["kernels_verified"])
