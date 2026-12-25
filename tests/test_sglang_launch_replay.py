"""Host-launch replay and independent evidence checks, no GPU needed."""

from contextlib import contextmanager
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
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
    def compatible_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = Path(tmp.name)
        script = run / "decode.sh"
        source = dict(class_name="V4", module="v4", sha256="generated", forward_line=1)
        case = dict(id="c", native=dict(source=source, class_name="V4"), default_backend="dsv4",
                    module="main", row=30, phase="target_verify", derived=False, group=0,
                    public_group=0, default_backend_reason="native", differences=[])
        actual = dict(source, sha256="source", expected_sha256="generated", forward_line=9,
                      match="compatible")
        result = dict(id="c", backend="dsv4", status="EXECUTED", capture="VERIFIED",
                      native=actual.copy(), profile="OFF", measured_forwards=1, sample_count=1,
                      runtime=dict(native=actual, backend="dsv4", layer_count=1))
        plan = dict(workbook="w", sheet="decode", requested_backend=None, cases=[result],
                    groups=[dict(cases=[dict(id="c", backend="dsv4")])])
        cfg = dict(cases=[case], sheet="decode")
        script.with_suffix(".json").write_text(json.dumps(cfg), encoding="utf-8")
        (run / "result.json").write_text(json.dumps(plan), encoding="utf-8")
        fw = dict(id="c", measure=True, backend="dsv4")
        (run / "forwards.jsonl").write_text(json.dumps(fw), encoding="utf-8")
        pt = run / "inputs" / (LOW + "-signature.pt")
        pt.parent.mkdir()
        pt.write_bytes(b"test")
        sample = save_layout(pt, evidence(LOW, ["split"]), tensors={}, arguments_sha256="args")
        (run / "captures.jsonl").write_text(json.dumps(sample), encoding="utf-8")
        return run, script, plan, sample

    def test_compatible_runtime_tracks_actual_source_in_samples_and_validation(self):
        run, script, _, sample = self.compatible_run()
        (run / "manifest.csv").write_text("workbook,sheet,script\nw,decode,decode.sh\n", encoding="utf-8")
        cfg = verify_module.read(script.with_suffix(".json"))
        with patch.object(sys, "argv", ["verify", str(run), "--run", str(run)]), \
                patch.object(sys, "path", list(sys.path)), \
                patch.object(verify_module, "check_host", return_value=(cfg, script)), \
                patch.object(verify_module, "verify_reports"):
            self.assertEqual(verify_module.main(), 0)
        with (run / "validation.csv").open(encoding="utf-8-sig", newline="") as f:
            row, = csv.DictReader(f)
        self.assertEqual((row["source_sha256"], row["expected_sha256"], row["source_match"]),
                         ("source", "generated", "compatible"))
        sample["native_sha256"] = "generated"
        (run / "captures.jsonl").write_text(json.dumps(sample), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "wrong sample source"):
            verify_module.verify_run(run, script, NS(replay=False), None)

    def test_compatible_runtime_requires_matching_origin_and_independent_load(self):
        run, script, plan, _ = self.compatible_run()
        result = plan["cases"][0]
        original = result["runtime"]["native"]
        with patch.object(verify_module.subprocess, "run") as replay_call:
            for changes in (dict(expected_sha256=None), dict(expected_sha256="other"), dict(match="exact"),
                            dict(module="different"), dict(class_name="Another"), dict(forward_line=None),
                            dict(sha256=""), dict(sha256="generated", match="exact")):
                with self.subTest(changes=changes):
                    result["native"] = result["runtime"]["native"] = dict(original, **changes)
                    (run / "result.json").write_text(json.dumps(plan), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "native source mismatch"):
                        verify_module.verify_run(run, script, NS(replay=True), None)
            result["runtime"]["native"] = original
            for load in ({"native": dict(original, sha256="different")}, {}):
                result.pop("native", None)
                result.update(load)
                (run / "result.json").write_text(json.dumps(plan), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "native source mismatch"):
                    verify_module.verify_run(run, script, NS(replay=True), None)
            replay_call.assert_not_called()

    def test_inherited_forward_can_move_without_changing_alias_file(self):
        source = dict(class_name="V4", module="v4", sha256="alias", forward_line=1,
                      variants={"platform": dict(sha256="generated")})
        actual = dict(source, expected_sha256="alias", match="compatible", forward_line=2,
                      variants={"platform": dict(sha256="installed")})
        row = dict(id="c", native=actual.copy(), runtime=dict(native=actual))
        self.assertEqual(verify_module._verify_native(source, row), actual)
        row["native"]["variants"] = source["variants"]
        with self.assertRaisesRegex(ValueError, "native source mismatch"):
            verify_module._verify_native(source, row)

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

    def test_public_replay_follows_private_stages_excluding_nested_public_launchers(self):
        module = ModuleType("launch_fixture")
        probe = NS(limitations=[], untracked_launches=0)

        @contextmanager
        def observe(callback):
            module.observed = callback
            yield probe

        exec("""
import sys
def _stage1():
    observed(sys._getframe(), "_stage1_kernel")

def _stage2():
    def launch():
        observed(sys._getframe(), "_stage2_kernel")
    launch()

def inner():
    observed(sys._getframe(), "other")

def grouped():
    _stage1()
    inner()
    _stage2()
    _stage2()
""", vars(module))
        expected = ["_stage1_kernel", "_stage2_kernel", "_stage2_kernel"]
        record = dict(evidence("grouped", expected), host_policy="nearest_public")
        result = {}
        with patch.dict(sys.modules, module_launch=NS(LaunchProbe=observe), launch_fixture=module):
            with replay._observe_replay(module.grouped, record, result):
                module.grouped()
            self.assertEqual(result["replay_kernels"], expected)
            self.assertTrue(result["replay_kernels_verified"])
            with self.assertRaisesRegex(ValueError, "sequence"):
                with replay._observe_replay(module.grouped, record, {}):
                    module.grouped()
                    module.grouped()
            # Private launchers recorded before public-host selection keep
            # the original direct-launch rules and remain replayable.
            old = evidence("_stage1", ["_stage1_kernel"])
            with replay._observe_replay(module._stage1, old, result):
                module._stage1()
            self.assertTrue(result["replay_kernels_verified"])
            with self.assertRaisesRegex(ValueError, "public host"):
                replay.validate_launch_record(dict(old, host_policy="nearest_public"))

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
    def test_dsa_views_and_splitk_workspace_round_trip(self):
        import torch
        q = torch.zeros((2, 8, 576), dtype=torch.bfloat16)
        lse = torch.empty(32, dtype=torch.float32)
        acc = torch.empty(32 * 512, dtype=torch.bfloat16)
        ids = torch.tensor([[[0, 1]], [[2, -1]]], dtype=torch.int32)
        args = dict(q_nope=q[:, :, :512], q_rope=q[:, :, 512:],
                    kv=torch.zeros((3, 1, 576), dtype=torch.float8_e4m3fn),
                    indices=ids, sm_scale=0.125, d_v=512, workspace=[(lse, acc)])
        host = "triton_sparse_mla_decode_splitk"
        replay.validate_indices(args, host_function=host)
        replay.validate_indices(dict(args, workspace=[]), host_function=host)
        saved = dict(args, q_nope={"seed": 1}, q_rope={"seed": 2}, kv={"seed": 3},
                     workspace=[({"seed": 4}, {"seed": 5})])
        restored = replay.rebuild(saved, replay.describe(args), "cpu")
        self.assertIsInstance(restored["workspace"], list)
        self.assertIsInstance(restored["workspace"][0], tuple)
        self.assertEqual(restored["q_nope"].untyped_storage().data_ptr(),
                         restored["q_rope"].untyped_storage().data_ptr())
        self.assertEqual(restored["q_rope"].storage_offset(), 512)
        self.assertEqual(restored["q_nope"].stride(), q.stride())
        self.assertEqual(restored["indices"].tolist(), ids.tolist())
        replay.validate_indices(restored, host_function=host)
        for bad in (dict(kv=torch.empty((3, 1, 656), dtype=torch.float8_e4m3fn)),
                    dict(q_rope=q[:1]), dict(q_rope=args["q_rope"].float()),
                    dict(workspace=[(acc, lse)]), dict(indices=ids + 1)):
            with self.assertRaises(ValueError):
                replay.validate_indices(dict(args, **bad), host_function=host)
        prefill = "triton_sparse_mla_fwd"
        args.pop("workspace")
        args.update(topk_length=torch.tensor([2, 1]), max_topk_length=2)
        replay.validate_indices(args, host_function=prefill)
        for bad in (dict(max_topk_length=3), dict(topk_length=torch.tensor([2, 3]))):
            with self.assertRaises(ValueError):
                replay.validate_indices(dict(args, **bad), host_function=prefill)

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
