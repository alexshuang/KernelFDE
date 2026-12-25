import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    import module_capture as capture
    import module_replay as replay


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.module = ModuleType("test_toy_attn")
        self.writes = []
        self.calls = []
        self.case = {"id": "draft.86", "module": "mtp", "row": 86, "phase": "draft_decode"}
        self.step = {"round": 0, "substep": 0}

        def attn(pos):
            self.calls.append(pos)
            return pos

        self.module.attn = self.original = attn
        for ctx in (
            patch.dict(os.environ, {"TRITON_DUMP_DIR": "old"}),
            patch.dict(sys.modules, {self.module.__name__: self.module,
                                     "tritonx.replay": SimpleNamespace(
                                         get_func_name=lambda fn: fn.__name__,
                                         _compute_inputs_sha256=lambda args: replay.digest(args)[:12])}),
            patch.object(capture, "_load_dumper", return_value=self.dump_inputs),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def dump_inputs(self, fn, **options):
        self.assertEqual(options.get("sampling", "all"), "all")
        self.assertFalse(options.get("overwrite", False))

        def wrapped(*args, **kwargs):
            d = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs"
            d.mkdir(parents=True, exist_ok=True)
            bound = inspect.signature(fn).bind(*args, **kwargs)
            bound.apply_defaults()
            sha = sys.modules["tritonx.replay"]._compute_inputs_sha256(bound.arguments)
            pt = d / f"{fn.__name__}-{sha}.pt"
            if not pt.exists():
                self.writes.append(fn.__name__)
                pt.write_bytes(b"sample")
            return fn(*args, **kwargs)

        return wrapped

    def install(self, *names, optional=False, stage="decode"):
        targets = [{"module": self.module.__name__, "function": name,
                    "sampling": "all" if stage == "prefill" else "power_of_2",
                    "optional": optional} for name in names]
        runner = capture.Capture(targets, self.root, stage)
        runner.install()
        self.addCleanup(runner.close)
        return runner

    def test_power_of_two_per_formal_round_with_two_substeps(self):
        cap = self.install("attn")
        self.module.attn(-1)  # warmup
        for i in range(9):
            for substep in (0, 1):
                with cap.measure(self.case, {"round": i, "substep": substep}):
                    self.module.attn(2 * i + substep)
        self.module.attn(-2)  # independent profiling
        self.assertEqual(self.calls, [-1, *range(18), -2])
        self.assertEqual(len(cap.hits), 18)
        self.assertEqual([(item["round"] + 1, item["substep"]) for item in cap.records],
                         [(n, sub) for n in [1, 2, 4, 8] for sub in (0, 1)])
        self.assertEqual(len(self.writes), 8)
        self.assertEqual(len(list(self.root.glob("decode/inputs/*.pt"))), 8)
        self.assertEqual(os.environ["TRITON_DUMP_DIR"], "old")
        cap.close()
        self.assertIs(self.module.attn, self.original)

    def test_prefill_dedup_and_independent_cases(self):
        cap = self.install("attn", stage="prefill")
        for case_id in ["body_1", "body_1", "body_2"]:
            with cap.measure(dict(self.case, id=case_id, phase="prefill"), self.step):
                self.module.attn(73)
        self.assertEqual(len(self.writes), 1)
        self.assertEqual([item["new"] for item in cap.records], [True, False, False])
        self.assertEqual(cap.records[0]["path"], cap.records[1]["path"])
        self.assertEqual(cap.records[0]["path"], cap.records[2]["path"])
        for item in cap.records:
            path = Path(item["path"])
            self.assertEqual(path.parent.parent.name, "prefill")
            self.assertEqual(replay.metadata(path)["case_id"], "body_1")
            self.assertEqual(item["sample_case_id"], "body_1")
            self.assertTrue(item["replay_match"])

    def test_native_cache_across_workers_and_stages(self):
        original = self.install("attn")
        with original.measure(self.case, self.step):
            self.module.attn(5)
        original.close()
        pt = Path(original.records[0]["path"])
        sidecar = replay.layout_path(pt)
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (pt, sidecar)}
        repeated = self.install("attn")
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            with repeated.measure(dict(self.case, id="second"), self.step):
                self.assertEqual(self.module.attn(5), 5)
        self.assertNotIn("Captured TritonX", output.getvalue())
        self.assertFalse(repeated.records[0]["new"])
        self.assertTrue(repeated.records[0]["replay_match"])
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in before})
        repeated.close()
        prefill = self.install("attn", stage="prefill")
        with prefill.measure(dict(self.case, phase="prefill"), self.step):
            self.module.attn(5)
        self.assertEqual(self.calls, [5, 5, 5])
        self.assertEqual(self.writes, ["attn", "attn"])
        self.assertTrue((self.root / "prefill" / "inputs" / pt.name).is_file())
        self.assertEqual({p.name for p in self.root.iterdir()}, {"decode", "prefill"})

    def test_capture_records_runtime_source_after_compatible_change(self):
        runner = self.install("attn")
        case = dict(self.case, native={"class_name": "Native", "source": {"sha256": "generated"}},
                    runtime_native_sha256="installed")
        with runner.measure(case, self.step):
            self.module.attn(11)
        self.assertEqual(runner.records[0]["native_sha256"], "installed")

    def test_native_hit_without_a_valid_sidecar_never_invents_layout(self):
        runner = self.install("attn")
        pt = capture._native_path(self.root / "decode", self.original, dict(pos=11))
        pt.parent.mkdir(parents=True)
        pt.write_bytes(b"preexisting sample")
        layout = replay.layout_path(pt)
        for data in (None, b"{broken"):
            if data:
                layout.parent.mkdir()
                layout.write_bytes(data)
            with runner.measure(self.case, self.step):
                self.module.attn(11)
            record = runner.records[-1]
            self.assertFalse(record["new"])
            self.assertFalse(record["replay_match"])
            self.assertTrue(record["replay_reason"])
            self.assertEqual(layout.read_bytes() if layout.exists() else None, data)
        self.assertEqual(pt.read_bytes(), b"preexisting sample")
        self.assertEqual(self.calls, [11, 11])
        self.assertFalse(self.writes)

    def test_failed_sync_never_removes_existing_native_sample(self):
        cap = self.install("attn")
        with cap.measure(self.case, self.step):
            self.module.attn(7)
        with self.assertRaisesRegex(RuntimeError, "sync failed"):
            with cap.measure(self.case, self.step):
                self.module.attn(7)
                self.module.attn(8)
                raise RuntimeError("sync failed")
        old, = cap.records
        self.assertEqual(list(self.root.rglob("*.pt")), [Path(old["path"])])
        self.assertEqual(list(self.root.rglob("*.json")), [Path(old["layout"])])
        with cap.measure(self.case, self.step):
            self.module.attn(8)
        self.assertTrue(cap.records[-1]["new"])
        self.assertEqual(len(list(self.root.rglob("*.pt"))), 2)

    def test_shared_runner_only_captures_active_phase(self):
        self.module.extend = self.original
        cap = self.install("attn", "extend")
        with cap.measure(dict(self.case, targets_to_capture=[cap.targets[1]]), self.step):
            self.module.attn(1)
            self.module.extend(2)
        self.assertEqual(self.calls, [1, 2])
        self.assertEqual([r["target"] for r in cap.records], ["test_toy_attn:extend"])

    def test_rejected_verify_fallback_and_fa3_inner_call(self):
        def verify(pos):
            return False

        def fa3(pos):
            return self.module.attn(pos)

        self.module.verify, self.module.fa3 = verify, fa3
        cap = self.install("verify", "optional_missing", "fa3", "attn", optional=True)
        with cap.measure(self.case, self.step):
            if not self.module.verify(17):
                self.module.fa3(17)
        self.assertEqual(self.calls, [17])
        self.assertEqual(len(cap.records), 1)
        self.assertEqual(cap.records[0]["target"], "test_toy_attn:attn")
        self.assertEqual(len(list(self.root.rglob("*.pt"))), 1)
        self.assertIn("test_toy_attn:optional_missing", cap.unavailable)

    def test_rejected_same_hash_never_supplies_a_later_successful_call(self):
        def verify(pos):
            return pos > 0

        self.module.verify = verify
        cap = self.install("verify", optional=True)
        with patch.object(sys.modules["tritonx.replay"], "_compute_inputs_sha256", return_value="samehash"):
            with cap.measure(self.case, self.step):
                self.assertFalse(self.module.verify(0))
                self.assertTrue(self.module.verify(1))
        self.assertEqual(self.writes, ["verify", "verify"])
        self.assertEqual(len(cap.records), 1)
        self.assertEqual(cap.records[0]["arguments_sha256"], replay.describe({"pos": 1})["arguments_sha256"])

    def test_restores_environment_and_symbols_after_errors(self):
        with self.assertRaisesRegex(RuntimeError, "no_such_symbol"):
            self.install("attn", "no_such_symbol")
        self.assertIs(self.module.attn, self.original)

        def broken(pos):
            raise RuntimeError("test launch failure")

        self.module.broken = broken
        cap = self.install("broken")
        with self.assertRaisesRegex(RuntimeError, "test launch failure"):
            with cap.measure(self.case, self.step):
                self.module.broken(0)
        self.assertEqual(os.environ["TRITON_DUMP_DIR"], "old")
        self.assertFalse(cap.records)
        self.assertFalse(list(self.root.rglob("*.pt")))

    def test_existing_tritonx_wrapper_never_dumps(self):
        def decorated(pos, *, dump=True):
            self.assertFalse(dump)
            return self.original(pos)

        decorated.__decorator_name__ = "dump_inputs"
        decorated.__wrapped__ = self.original
        self.module.attn = decorated
        cap = self.install("attn")
        self.module.attn(0)
        with cap.measure(self.case, self.step):
            self.module.attn(1)
        self.assertEqual(self.calls, [0, 1])
        self.assertEqual(len(self.writes), 1)

    def test_binding_and_integrity(self):
        cap = self.install("attn")
        with cap.measure(self.case, self.step):
            self.module.attn(1)
        path = Path(cap.records[0]["path"])
        sidecar = replay.layout_path(path)
        sidecar_bytes = sidecar.read_bytes()
        data = json.loads(sidecar_bytes)
        data["row"] = 9
        sidecar.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "modified layout"):
            replay.metadata(path)
        sidecar.write_bytes(sidecar_bytes)
        path.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "does not match"):
            replay.metadata(path)

    def test_candidates(self):
        def functions(backend, phase):
            return {t["function"] for t in capture.attention_targets(backend, phase)}

        self.assertEqual(functions("triton", "draft_decode"), {"decode_attention_fwd"})
        self.assertIn("verify_shared_kv_fwd", functions("triton", "target_verify"))
        self.assertIn("extend_attention_fwd", functions("triton", "draft_extend"))
        self.assertIn("triton_vllm_flash_attn_varlen_func", functions("fa3", "decode"))
        self.assertIn("flash_attn_with_kvcache", functions("fa3", "prefill"))
        with patch.object(sys, "path", [str(ASSETS), *sys.path]):
            self.assertIn("flash_mla_with_kvcache", functions("dsv4", "dspark"))
            self.assertIn("flash_mla_with_kvcache", functions("dsa", "target_verify"))
            self.assertIn("sparse_prefill_fwd", functions("dsa", "prefill"))
        with self.assertRaises(ValueError):
            functions("unknown", "decode")

    def test_sparse_extension_capture_and_owner_restore(self):
        calls = []
        def extension(*args):
            calls.append(args)
        target = dict(module=self.module.__name__, owner="flash_mla_cuda",
                      function="sparse_prefill_fwd", sampling="all")
        owner = self.module.flash_mla_cuda = SimpleNamespace(sparse_prefill_fwd=extension)
        cap = capture.Capture([target], self.root, "prefill")
        with patch.object(sys, "path", [str(ASSETS), *sys.path]):
            cap.install()
            with cap.measure(dict(self.case, backend="dsa"), self.step):
                owner.sparse_prefill_fwd(1, 2, 3, 0.5, 512, None, None)
            cap.close()
        self.assertIs(owner.sparse_prefill_fwd, extension)
        self.assertEqual(calls, [(1, 2, 3, 0.5, 512, None, None)])
        sidecar = replay.metadata(cap.records[0]["path"])
        self.assertEqual((sidecar["owner"], sidecar["backend"]), ("flash_mla_cuda", "dsa"))

    def test_scheduler_round_trip_and_native_identity(self):
        class FlashMLASchedMeta:
            class Config(SimpleNamespace):
                pass
            def __init__(self):
                self.config = None
                self.have_initialized = False
                self.tile_scheduler_metadata = None
                self.num_splits = None

        FlashMLASchedMeta.__module__ = "sgl_kernel.flash_mla"
        scheduler = FlashMLASchedMeta()
        scheduler.have_initialized = True
        scheduler.config = scheduler.Config(b=2, s_q=6, topk=128)
        flash = SimpleNamespace(get_mla_metadata=lambda: (FlashMLASchedMeta(), None))
        with patch.dict(sys.modules, {"sgl_kernel.flash_mla": flash}):
            packed = replay.pack_scheduler(scheduler)
            replacement = replay.unpack_scheduler(json.loads(json.dumps(packed)))
        self.assertEqual(vars(replacement), vars(scheduler))

        def attention(q, tile_scheduler_metadata):
            self.assertIs(tile_scheduler_metadata, scheduler)
            return q
        self.module.attention = attention
        cap = self.install("attention")
        with cap.measure(dict(self.case, backend="dsv4"), self.step):
            self.assertEqual(self.module.attention(2, scheduler), 2)
        self.assertEqual(len(cap.records), 1)

    def test_scheduler_in_variadic_keywords_is_packed_without_changing_native_call(self):
        class FlashMLASchedMeta:
            def __init__(self):
                self.have_initialized = False

        FlashMLASchedMeta.__module__ = "flash_mla.flash_mla_interface"
        scheduler = FlashMLASchedMeta()
        calls = []

        def triton_fp8_attention_fwd(q, **_unused):
            calls.append((q, _unused))
            _unused["tile_scheduler_metadata"].have_initialized = True
            return q

        self.module.triton_fp8_attention_fwd = triton_fp8_attention_fwd
        cap = self.install("triton_fp8_attention_fwd")
        seen = []

        def dump(fn, **opts):
            def wrapper(*args, **kwargs):
                bound = inspect.signature(fn).bind(*args, **kwargs)
                seen.append(bound.arguments)
                return self.dump_inputs(fn, **opts)(*args, **kwargs)
            return wrapper

        cap._dump_inputs = dump
        params = dict(tile_scheduler_metadata=scheduler, block_table=None, causal=False)
        with cap.measure(self.case, self.step):
            self.assertEqual(self.module.triton_fp8_attention_fwd(3, **params), 3)
        self.assertEqual(calls, [(3, params)])
        self.assertIs(calls[0][1]["tile_scheduler_metadata"], scheduler)
        self.assertTrue(scheduler.have_initialized)
        packed = dict(flashmla_provider="flash_mla", state=dict(have_initialized=False))
        self.assertEqual(seen, [dict(q=3, _unused=dict(params, tile_scheduler_metadata=packed))])
        self.assertEqual(cap.records[0]["var_keyword"], "_unused")
        self.assertEqual(Path(cap.records[0]["path"]).name,
                         f"triton_fp8_attention_fwd-{replay.digest(seen[0])[:12]}.pt")


class FloatTensor(dict):
    pass


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch is optional on the generator HOST")
class LayoutTests(unittest.TestCase):
    def test_native_cache_does_not_replace_indices_or_strides(self):
        import torch
        module = ModuleType("test_native_collision")
        calls = []

        def attn(indices):
            calls.append(indices.tolist())

        module.attn = attn

        def dump(fn, **options):
            def wrapped(indices):
                pt = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs/attn-abc123.pt"
                pt.parent.mkdir(exist_ok=True)
                if not pt.exists():
                    torch.save({"func_name": "attn", "inputs": {"indices": indices}}, pt)
                return fn(indices)
            return wrapped

        # TritonX gives all these tensors the same signature (dtype and shape).
        tx = SimpleNamespace(get_func_name=lambda fn: fn.__name__,
                             _compute_inputs_sha256=lambda args: "abc123")
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
            module.__name__: module, "tritonx.replay": tx,
        }), patch.object(capture, "_load_dumper", return_value=dump):
            cap = capture.Capture([dict(module=module.__name__, function="attn")], tmp, "decode")
            cap.install()
            try:
                for i, idx in enumerate((torch.tensor([1, 3]), torch.tensor([3, 1]), torch.arange(5)[1::2])):
                    with cap.measure(dict(id=str(i), phase="decode", module="toy"), dict(round=0, substep=0)):
                        module.attn(idx)
            finally:
                cap.close()
            self.assertEqual(len(list(Path(tmp).rglob("*.pt"))), 1)
            self.assertEqual([r["new"] for r in cap.records], [True, False, False])
            self.assertEqual([r["replay_match"] for r in cap.records], [True, False, False])
            self.assertEqual(calls, [[1, 3], [3, 1], [1, 3]])
            self.assertEqual(replay.metadata(cap.records[-1]["path"])["case_id"], "0")

    def test_triton_fp8_variadic_inputs_with_scheduler_and_shared_splits(self):
        import torch

        class FlashMLASchedMeta:
            class Config(SimpleNamespace):
                pass

            def __init__(self):
                self.config = None
                self.tile_scheduler_metadata = None
                self.num_splits = None

        FlashMLASchedMeta.__module__ = "sgl_kernel.flash_mla"
        flash = SimpleNamespace(get_mla_metadata=lambda: (FlashMLASchedMeta(), None))
        scheduler = FlashMLASchedMeta()
        scheduler.config = scheduler.Config(b=2, s_q=1, topk=2)
        scheduler.tile_scheduler_metadata = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        scheduler.num_splits = torch.tensor([0, 1, 2], dtype=torch.int32)
        module = ModuleType("test_triton_fp8")
        calls = []

        def triton_fp8_attention_fwd(q, k_cache, head_dim_v, softmax_scale, indices, attn_sink=None,
                                    extra_k_cache=None, extra_indices_in_kvcache=None,
                                    topk_length=None, extra_topk_length=None, **_unused):
            calls.append((_unused, indices.tolist(), extra_indices_in_kvcache.tolist()))

        def dump(fn, **options):
            # Match TritonX 1fb7d52 signature binding and floating input encoding.
            def wrapper(*args, **kwargs):
                bound = inspect.signature(fn).bind(*args, **kwargs)
                bound.apply_defaults()
                folder = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs"
                folder.mkdir(exist_ok=True)
                torch.save(dict(func_name=fn.__name__, inputs=dict(bound.arguments, q=dict(seed=9))),
                           folder / (fn.__name__ + "-test.pt"))
                return fn(*args, **kwargs)
            return wrapper

        module.triton_fp8_attention_fwd = triton_fp8_attention_fwd
        target = dict(module=module.__name__, function="triton_fp8_attention_fwd")
        params = dict(q=torch.empty(2, 1, 2, 512, dtype=torch.bfloat16),
                      k_cache=torch.zeros(2, 4, 1, 584, dtype=torch.uint8),
                      head_dim_v=512, softmax_scale=0.125,
                      indices=torch.tensor([[[3, -1]], [[4, 7]]], dtype=torch.int32),
                      extra_k_cache=torch.zeros(2, 2, 1, 584, dtype=torch.uint8),
                      extra_indices_in_kvcache=torch.tensor([[[1, 0]], [[3, -1]]], dtype=torch.int32),
                      topk_length=torch.tensor([1, 2]), extra_topk_length=torch.tensor([2, 1]),
                      tile_scheduler_metadata=scheduler, num_splits=scheduler.num_splits,
                      block_table=None, cache_seqlens=None, causal=False, is_fp8_kvcache=True)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
            module.__name__: module, "sgl_kernel.flash_mla": flash,
            "tritonx.replay": SimpleNamespace(get_func_name=lambda fn: fn.__name__,
                                              _compute_inputs_sha256=lambda args: "test"),
        }), patch.object(capture, "_load_dumper", return_value=dump):
            cap = capture.Capture([target], tmp, "decode")
            cap.install()
            try:
                with cap.measure(dict(id="v4", module="body", phase="target_verify"),
                                 dict(round=0, substep=0)):
                    module.triton_fp8_attention_fwd(**params)
            finally:
                cap.close()
            path = cap.records[0]["path"]
            self.assertIn("_unused.tile_scheduler_metadata.state.num_splits",
                          replay.metadata(path)["tensors"])
            replay.replay(path, "cpu", check_only=True)
            self.assertEqual(len(calls), 1)
            replay.replay(path, "cpu")
            self.assertEqual(len(calls), 2)
            original, restored = calls[0][0], calls[1][0]
            self.assertEqual(set(original), set(restored))
            self.assertEqual(calls[0][1:], calls[1][1:])
            obj = restored["tile_scheduler_metadata"]
            self.assertIsInstance(obj, FlashMLASchedMeta)
            self.assertIsNot(obj, scheduler)
            self.assertEqual(obj.config, scheduler.config)
            self.assertIs(obj.num_splits, restored["num_splits"])
            self.assertTrue(torch.equal(obj.tile_scheduler_metadata, scheduler.tile_scheduler_metadata))
            self.assertTrue(restored["is_fp8_kvcache"])
            self.assertIsNone(restored["block_table"])

    def test_restore_shared_kv_offsets_masks_and_mixed_precision(self):
        import torch
        cache = torch.empty((8, 576), dtype=torch.bfloat16)
        keys, values = cache[:, 512:], cache[:, :512]
        indices = torch.arange(9, dtype=torch.int32)[1::2]
        mask = torch.tensor([True, False]).expand(3, 2)
        args = dict(k=keys, v=values, repeated=keys, extra=(indices, mask), scale=1.0,
                    custom_mask=torch.tensor([0.0, float("-inf")]))
        metadata = replay.describe(args)
        saved = dict(args, k=FloatTensor(seed=5), v=FloatTensor(seed=6),
                     custom_mask=FloatTensor(seed=8),
                     repeated=FloatTensor(seed=5), extra=(indices.clone(), mask.clone()))
        restored = replay.rebuild(saved, metadata, "cpu")
        self.assertEqual(restored["k"].stride(), (576, 1))
        self.assertEqual(restored["k"].storage_offset(), 512)
        self.assertEqual(restored["k"].untyped_storage().data_ptr(),
                         restored["v"].untyped_storage().data_ptr())
        self.assertIs(restored["k"], restored["repeated"])
        self.assertTrue(torch.equal(restored["extra"][0], indices))
        self.assertTrue(torch.equal(restored["custom_mask"], args["custom_mask"]))
        self.assertEqual(restored["extra"][1].stride(), (0, 1))
        self.assertTrue(torch.equal(restored["k"], replay.rebuild(saved, metadata, "cpu")["k"]))
        saved["extra"][0].add_(1)
        with self.assertRaisesRegex(ValueError, "indices differ"):
            replay.rebuild(saved, metadata, "cpu")

    def test_replay_trusted_file(self):
        import torch
        module = ModuleType("test_local_entry")
        calls = []

        def run(v, idx, *, stride=4):
            calls.append((tuple(v.stride()), idx.tolist(), stride))

        module.run = run
        tx = ModuleType("tritonx")
        tx.replay = SimpleNamespace(FloatTensor=FloatTensor)
        with TemporaryDirectory() as tmp, patch.object(FloatTensor, "__module__", "tritonx.replay"), patch.dict(sys.modules, {
            module.__name__: module, "tritonx": tx, "tritonx.replay": tx.replay,
        }):
            original = dict(v=torch.empty(4, 8)[:, :3], idx=torch.ones(3, dtype=torch.int32), stride=4)
            src = Path(tmp) / "decode" / "inputs" / "run-hash.pt"
            src.parent.mkdir(parents=True)
            saved = dict(original, v=FloatTensor(seed=7), idx="3xi32=1")
            torch.save({"func_name": "run", "inputs": saved}, src)
            cap = capture.Capture([], tmp, "decode")
            record = cap._commit(dict(case_id="q", target=module.__name__ + ":run"),
                                 src, replay.describe(original), new=True)
            replay.replay(record["path"], "cpu")
            self.assertEqual(calls, [((8, 1), [1, 1, 1], 4)])

    def test_invalid_indices_and_splits(self):
        import torch
        args = dict(q=torch.empty(2, 3, 4), kv_indptr=torch.tensor([0, 2, 3]),
                    kv_indices=torch.tensor([0, 1, 7]), k_buffer=torch.empty(8, 1, 4),
                    num_kv_splits=torch.tensor([2, 1]), max_kv_splits=2)
        replay.validate_indices(args)
        args["kv_indices"][-1] = 8
        with self.assertRaisesRegex(ValueError, "outside cache"):
            replay.validate_indices(args)
        args["kv_indices"][-1] = 7
        args["num_kv_splits"][0] = 3
        with self.assertRaisesRegex(ValueError, "split"):
            replay.validate_indices(args)

    def test_sparse_indices_empty_page_table_and_compressed_store(self):
        import torch
        args = dict(q=torch.empty(2, 1, 3, 8), k_cache=torch.empty(2, 4, 1, 8),
                    block_table=torch.empty(2, 0, dtype=torch.int32),
                    cache_seqlens=torch.tensor([5, 6]), indices=torch.tensor([[[1, -1]], [[6, 7]]]))
        replay.validate_indices(args)
        args.update(extra_k_cache=torch.empty(1, 2, 1, 8),
                    extra_indices_in_kvcache=torch.tensor([[[0, -1]], [[1, 0]]]),
                    extra_topk_length=torch.tensor([1, 2]))
        replay.validate_indices(args)
        args["extra_indices_in_kvcache"][1, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, "outside cache"):
            replay.validate_indices(args)
        with self.assertRaisesRegex(ValueError, "outside cache"):
            replay.validate_indices(dict(backend="triton", _unused=args), "_unused")
        args["extra_indices_in_kvcache"][1, 0, 0] = 1
        args["extra_topk_length"][1] = 3
        with self.assertRaisesRegex(ValueError, "extra_topk_length"):
            replay.validate_indices(args)
        with self.assertRaisesRegex(ValueError, "Missing sparse indices"):
            replay.validate_indices(dict(args, extra_indices_in_kvcache=None))
        with self.assertRaisesRegex(ValueError, "index dtype"):
            replay.validate_indices(dict(args, indices=args["indices"].float()))

    def test_hcu_transposed_kv_and_inactive_pages(self):
        import torch
        args = dict(q=torch.empty(2, 1, 3, 8), cu_seqlens_q=torch.tensor([0, 1, 2]),
                    k_cache=torch.empty(3, 1, 4, 8), v_cache=torch.empty(3, 1, 8, 4),
                    cache_seqlens=torch.tensor([5, 3]), block_table=torch.tensor([[2, 1], [1, -1]]))
        replay.validate_indices(args)
        args["block_table"][0, 1] = 3
        with self.assertRaisesRegex(ValueError, "outside cache"):
            replay.validate_indices(args)
