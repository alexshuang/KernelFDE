"""Validate the native wrapper contract, phase separation and offline resolution."""
import gzip
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SKILL = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx"
sys.path[:0] = [str(SKILL / "assets"), str(SKILL / "scripts")]
from module_profile import extract_kernels
from module_schedule import steps, build_groups
from module_plan import plan_workbook

class Runtime(unittest.TestCase):
    def test_worker_separates_timing_profile_and_capture(self):
        from module_worker import _run_case
        seq = []
        step = dict(round=0, substep=0, measure=True, profile=True, query_lens=[1, 1])
        case = dict(id="r17", module="block", phase="decode", rank=0, row=17, targets=[17],
                    source="fixture", differences=[], steps=[step], hidden_size=8, spec={"hc": False},
                    dtype="bfloat16", q_heads=2, kv_heads=1, head_dim=4, v_dim=4,
                    logical_shapes=[[2, 2, 1, 4]], logical_dtypes=["BF16"],
                    targets_to_capture=[dict(module="test", function="attention")])
        observed = {"attention": [{"shape": [2, h, 4], "dtype": "torch.bfloat16"} for h in [2,1,1]]}

        def forward():
            seq.append("forward")
            return SimpleNamespace(shape=(2, 8))

        def profile(session, case, step, run, opts, path):
            seq.append("profile")
            run()
            return {"kernels": 1}

        session = SimpleNamespace(metadata={"observed": observed}, prepare=lambda *_: forward)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.pt"
            path.write_bytes(b"fixture")
            @contextmanager
            def measured(c, s):
                seq.append("capture")
                yield
                cap.records.append(dict(path=str(path), new=True, target="test:attention"))
            cap = SimpleNamespace(measure=measured, records=[], hits=[])
            args = SimpleNamespace(backend="triton", warmup=1, repeat=2, trace_dir=Path(tmp))
            fake = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
            result = {}
            with patch.dict(sys.modules, torch=fake), patch("module_worker.profile_forward", profile):
                _run_case(session, cap, case, args, Path(tmp), result)
            self.assertEqual(seq, ["forward"]*3 + ["profile","forward","capture","forward"])
            self.assertEqual(result["latency_ms"]["samples"], 2)
            self.assertEqual(result["profile"], "VERIFIED")
            self.assertEqual(result["new_files"], 1)

    def test_check_physical_dtypes(self):
        from module_worker import _check_capture
        c = dict(q_heads=2, head_dim=128, kv_dtype="fp8_e4m3", dtype="bfloat16")
        tensors = dict(q=dict(dtype="bfloat16", shape=[2, 2, 128]),
                       k_buffer=dict(dtype="float8_e4m3fn"), v_buffer=dict(dtype="float8_e4m3fn"))
        samples = [dict(target="sglang.kernels.ops.attention.decode_attention:decode_attention_fwd",
                        tensors=tensors)]
        _check_capture(c, dict(query_lens=[1,1]), samples)
        tensors["v_buffer"]["dtype"] = "bfloat16"
        with self.assertRaisesRegex(RuntimeError, "v_buffer"):
            _check_capture(c, dict(query_lens=[1,1]), samples)

    def test_advance_ragged_requests_and_step_window(self):
        c = dict(phase="draft_decode", batch=16, q_len=1, draft_tokens=3, kv_len=4608,
                 substeps=2, family="qwen", accept_probability=0.8)
        items = list(steps(c, 9, 123))
        self.assertEqual(len(items), 18)
        self.assertEqual(items[0]["prefix_lens"], [4607] * 16)
        self.assertEqual(items[1]["prefix_lens"], [4608] * 16)
        self.assertEqual(items[0]["accepted"], items[1]["accepted"])
        self.assertEqual(items[2]["prefix_lens"], [4607 + n for n in items[0]["accepted"]])
        self.assertEqual(items[-2:], list(steps(c, 1, 123, first=8)))
        self.assertTrue(all(1 <= n <= 4 for s in items for n in s["accepted"]))

    def test_profile_and_device_attribution(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.trace.json.gz"
            def write(events):
                with gzip.open(path, "wt", encoding="utf-8") as f:
                    json.dump({"traceEvents": events}, f)
            events = [{"cat": "cpu_op", "ts": 3, "dur": 30, "name": "attention/c1"}]
            write(events)
            with self.assertRaisesRegex(RuntimeError, "no timed device"):
                extract_kernels(path)
            events += [
                {"cat": "cuda_runtime", "ts": 6, "args": {"correlation": 12}},
                {"cat": "kernel", "name": "foo", "dur": 4, "ts": 30,
                 "args": {"correlation": 12, "stream": 8, "device": 0}},
                {"cat": "kernel", "name": "foo", "dur": 16, "ts": 20, "args": {"device": 0}},
                {"cat": "gpu_memcpy", "name": "copy", "dur": 12, "ts": 7},
            ]
            write(events)
            self.assertEqual(extract_kernels(path), 2)
            self.assertFalse((path.parent / "kernel_summary.csv").exists())
            self.assertEqual((path.parent / "kernels.csv").read_text().count("foo,"), 2)
            self.assertIn("attention/c1", (path.parent / "kernels.csv").read_text())


class NativeLayerTest(unittest.TestCase):
    def test_external_wrapper_uses_imported_forward_and_restores_inputs(self):
        """Detect replacement classes, accidental full-model calls and in-place mutation."""
        class Tensor:
            shape = (4, 8)
            dtype = "bfloat16"
            value = 5

            def stride(self):
                return (8, 1)

            def clone(self):
                return self.value

            def copy_(self, value):
                self.value = value

        class Native:
            calls = 0

            def modules(self):
                return [self]

            def forward(self, hidden_states):
                self.calls += 1
                hidden_states.value += 3
                return hidden_states.value

        tensor = Tensor()
        case = dict(family="qwen", native={"class_name": "Native", "source": {"layer_stack": True}})
        config = SimpleNamespace(workload=case)
        batch = SimpleNamespace(positions=Tensor())
        model_adapter = SimpleNamespace(
            build=Mock(side_effect=lambda cls, *args: cls()),
            prepare=lambda *args: dict(hidden_states=tensor),
            invoke=lambda layer, inputs, *args: layer.forward(**inputs))
        fake = SimpleNamespace(nn=SimpleNamespace(Module=object), is_tensor=lambda x: isinstance(x, Tensor))
        modules = {"torch": fake,
                   "sglang.srt.layers.radix_attention": SimpleNamespace(RadixAttention=str),
                   "sglang.srt.layers.logits_processor": SimpleNamespace(LogitsProcessorOutput=SimpleNamespace)}
        spec = importlib.util.spec_from_file_location("test_entry", SKILL / "assets/module_models/entry.py")
        entry = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(entry)
            entry.load_native = lambda _: (Native, {"file": "fixture.py"})
            entry.adapter_for = lambda _: model_adapter
            model = entry.EntryClass(config)
            self.assertEqual(model_adapter.build.call_args.args[1]["native"]["source"], {"file": "fixture.py"})
            self.assertTrue(case["native"]["source"]["layer_stack"])
            self.assertIs(type(model.layer), Native)
            self.assertIs(model.layer.forward.__func__, Native.forward)
            model.prepare(case, batch)
            for _ in range(2):
                model.reset_inputs()
                result = model.forward(None, batch.positions, batch)
                self.assertEqual(result.hidden_states, 8)
            self.assertEqual(model.layer.calls, 2)
            model_adapter.build = lambda *args: object()
            with self.assertRaises(NotImplementedError):
                entry.EntryClass(config)

    def test_native_flat_and_split_input_layout(self):
        from module_worker import _observe
        c = dict(hidden_size=8, q_heads=2, kv_heads=1, head_dim=4, v_dim=4, dtype="bfloat16")
        x = lambda *dims: dict(shape=list(dims), dtype="torch.bfloat16")
        session = SimpleNamespace(metadata={"observed": dict(attention=[x(2, 8), x(2, 4), x(2, 4)])})
        step, out = dict(query_lens=[1, 1]), SimpleNamespace(shape=(2, 8))
        self.assertIn("attention", _observe(c, step, out, session))
        c.update(layout="absorbed_mla", head_dim=6, spec=dict(rope=2, nonrope=1, o_width=3))
        session.metadata["observed"] = dict(attention=[x(2, 2, 4), None, None], q_rope=x(2, 2, 2))
        self.assertEqual(_observe(c, step, out, session)["branch"], "split_mla")
        session.metadata["observed"]["attention"][0] = x(2, 5)
        with self.assertRaisesRegex(RuntimeError, "attention input"):
            _observe(c, step, out, session)

    @unittest.skipUnless(os.getenv("SGLANG_SHAPE_FIXTURES") and os.getenv("SGLANG_TEST_SOURCE"),
                         "original workbook directory and SGLang checkout")
    def test_native_sources_and_incompatible_groups(self):
        from module_native import bind
        from module_source import SourceTree
        source = SourceTree(os.environ["SGLANG_TEST_SOURCE"], os.getenv("SGLANG_TEST_REF"))
        root = Path(os.environ["SGLANG_SHAPE_FIXTURES"])
        from collections import Counter
        from module_sglang import _config, _server_options
        defaults = Counter()
        for path in sorted(root.glob("shape*.xlsx")):
            for tab in plan_workbook(path):
                tab.update(capture_attention=True, dump_targets=[])
                for case in tab["cases"]:
                    bind(case, source)
                    native = case["native"]
                    self.assertIn("forward_args", native["source"])
                    self.assertFalse(case.get("unsupported_reason"), (path, case.get("unsupported_reason")))
                    defaults[case["default_backend"]] += 1
                    if case["family"] in ("glm", "v4"):
                        self.assertTrue(native["backend_source"]["sha256"])
                        if case["stage"] == "decode":
                            self.assertEqual(case["history_len"], case["input_len"] + 512)
                        else:
                            for chunk in case["chunks"]:
                                self.assertEqual(chunk["position_lens"], chunk["prefix_lens"])
                for backend in (None, "triton", "fa3", "dsa", "dsv4"):
                    args = SimpleNamespace(backend=backend, page_size=None, row=None, module=None,
                                           phase=None, seed=17, rounds=1, dump=True, profile=False)
                    for group in build_groups(tab, args):
                        for case in group:
                            if case.get("unsupported_reason"):
                                self.assertIsNotNone(backend, case["unsupported_reason"])
                                self.assertNotIn("steps", case)
                                self.assertNotIn("targets_to_capture", case)
                            else:
                                self.assertTrue(case["targets_to_capture"])
                                self.assertTrue(case["steps"])
                                wanted = backend or case["default_backend"]
                                self.assertEqual(case["backend"], wanted)
                                self.assertEqual(_config(case)["num_hidden_layers"], 1)
                                opts = _server_options(case, wanted, 17, "dummy")
                                self.assertEqual(opts["attention_backend"], wanted)
                                self.assertEqual(opts["load_format"], "dummy")
                                if wanted in ("dsa", "dsv4"):
                                    self.assertEqual(opts["page_size"], 64 if wanted == "dsa" else 256)
                                    self.assertEqual(wanted, case["default_backend"])
        self.assertEqual(defaults, {"triton": 161, "dsa": 24, "dsv4": 123})


if __name__ == "__main__":
    unittest.main()
