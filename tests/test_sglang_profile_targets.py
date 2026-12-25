"""Synthetic Kineto traces for target selection, independent of Torch or GPUs."""
from contextlib import contextmanager
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    from module_profile import PROFILE_FIELDS, TRITON_FIELDS, _profile_suffix, profile_forward, profiler_rows
    from module_trace import Markers, correlate


class KernelInterface:
    def __init__(self, name, output):
        self.__name__, self.output = name, output

    def __getitem__(self, grid):
        return lambda x: self.run(x, grid=grid)

    def run(self, x, **kwargs):
        self.output(self.__name__)
        return x


class Trace:
    """Use overlapping GPU events enqueued on distinct streams after the CPU call ends."""
    def __init__(self):
        self.events = []
        self.tick = 0

    @contextmanager
    def record(self, label):
        self.tick += 1
        event = dict(cat="user_annotation", ts=self.tick, name=label, pid=1, tid=7)
        self.events.append(event)
        try:
            yield
        finally:
            self.tick += 1
            event["dur"] = self.tick - event["ts"]

    def launch(self, name):
        self.tick += 1
        self.events.append(dict(cat="hip_runtime", name="hipModuleLaunchKernel", pid=1, tid=7,
                                ts=self.tick, dur=0.1, args=dict(correlation=self.tick)))
        self.events.append(dict(cat="kernel", ts=self.tick + 500, dur=18, name=name, pid=0,
                                args=dict(correlation=self.tick, device=0, stream=self.tick % 2)))

    def stop_profile(self, profiler, activities, **kwargs):
        with gzip.open(kwargs["trace_filename"], "wt", encoding="utf8") as f:
            json.dump(dict(traceEvents=self.events), f)


class CausalProfile(unittest.TestCase):
    def setUp(self):
        self.trace = Trace()
        self.triton = NS(KernelInterface=KernelInterface)
        self.ops = ModuleType("sglang.kernels.ops.attention.toy")
        self.ops.split = KernelInterface("split_kernel", self.trace.launch)
        self.ops.combine = KernelInterface("combine_kernel", self.trace.launch)
        exec("""
def dual_scope(x):
    def launch():
        return split[(1,)](x)
    launch()
    combine.run(x, grid=(1,))
    combine.run(x, grid=(1,))
    return x

def decode_attention_fwd(x):
    return dual_scope(x)
""", vars(self.ops))
        self.modules = {self.ops.__name__: self.ops, "tritonx": None, "triton": self.triton}
        env = patch.dict(sys.modules, self.modules)
        env.start()
        self.addCleanup(env.stop)
        self.original = self.ops.decode_attention_fwd
        self.backend = NS(decode_attention_fwd=self.original)
        self.session = NS(runner=NS(attn_backend=self.backend))
        self.case = dict(id="r42", module="native", phase="decode", backend="triton",
                         targets_to_capture=[], profile_targets=[dict(
                             module=self.ops.__name__, function="decode_attention_fwd", trace_launches=True)])
        self.markers = Markers(self.trace.record)

    def test_bound_backend_without_dump_or_warmup(self):
        with self.markers.install(self.session, self.case):
            self.ops.split[1](1)  # other part of the same module, same kernel
            self.backend.decode_attention_fwd(1)
            self.ops.split[1](1)
        self.assertIs(self.backend.decode_attention_fwd, self.original)
        self.assertIs(self.ops.decode_attention_fwd, self.original)
        rows, targets, state, reason = correlate(self.trace.events, self.markers)
        self.assertEqual((len(rows), state, reason), (5, "VERIFIED", ""))
        self.assertEqual([r["logical_kernel"] for r in targets],
                         ["split_kernel", "combine_kernel", "combine_kernel"])
        self.assertEqual({r["host_function"] for r in targets}, {"dual_scope"})
        self.assertEqual({r["implementation"] for r in targets}, {"triton"})
        self.assertEqual(len({r["event_id"] for r in targets}), 3)
        self.assertGreater(len({r["stream"] for r in targets}), 1)
        self.assertTrue(all(r["start_us"] > 500 for r in targets))

    def test_fa3_delegating_to_triton_and_failure_unwinds(self):
        def flash_attn_with_kvcache(x):
            return self.ops.decode_attention_fwd(x)
        self.ops.fa3 = flash_attn_with_kvcache
        self.case.update(backend="fa3")
        self.case["profile_targets"].append(dict(module=self.ops.__name__, function="fa3"))
        with self.assertRaisesRegex(RuntimeError, "forward"):
            with self.markers.install(self.session, self.case):
                self.ops.fa3(1)
                raise RuntimeError("forward")
        self.assertIs(self.ops.fa3, flash_attn_with_kvcache)
        self.assertIs(self.ops.decode_attention_fwd, self.original)
        _, targets, state, _ = correlate(self.trace.events, self.markers)
        self.assertEqual(state, "VERIFIED")
        self.assertEqual(len(targets), 3)
        self.assertEqual({r["implementation"] for r in targets}, {"triton"})

    def test_profile_skips_internal_helpers_and_counts_each_launch(self):
        exec("""
def _stage1(x):
    return split[x](x)

def _stage2(x):
    return combine.run(x)

def grouped(x):
    _stage1(x)
    _stage2(x)

def normal(x):
    _stage2(x)

def decode_attention_fwd(x):
    grouped(x)
    normal(x)
""", vars(self.ops))
        with self.markers.install(self.session, self.case):
            self.ops.decode_attention_fwd(4)
        _, targets, state, _ = correlate(self.trace.events, self.markers)
        self.assertEqual(state, "VERIFIED")
        self.assertEqual([(r["host_function"], r["logical_kernel"]) for r in targets],
                         [("grouped", "split_kernel"), ("grouped", "combine_kernel"),
                          ("normal", "combine_kernel")])

    def test_private_scope_is_unverified_not_attributed_to_outer_runner(self):
        exec("""
def _scope(x):
    split[x](x)

def runner(x):
    _scope(x)
""", vars(self.ops))
        self.case["profile_targets"][0]["function"] = "_scope"
        with self.markers.install(self.session, self.case):
            self.ops.runner(1)
        rows, targets, state, reason = correlate(self.trace.events, self.markers)
        self.assertEqual((len(rows), targets, state), (1, [], "UNVERIFIED"))
        self.assertIn("No public host", reason)

    def test_native_attention_qualified_symbol_and_matching_scope(self):
        for backend, name, kernel in (
            ("fa3", "flash_attn_with_kvcache", "void flash::flash_fwd_kernel<Traits>"),
            ("dsv4", "flash_mla_with_kvcache", "void flash_mla::decode_kernel<float>"),
            ("dsa", "flash_mla_sparse_fwd", "void gfx93::fwd::sparse_attn_fwd_kernel<Traits>"),
        ):
            with self.subTest(backend=backend):
                trace = Trace()
                markers = Markers(trace.record)
                def original():
                    trace.launch("cast")
                    trace.launch(kernel)
                    trace.launch("fill_kernel")
                setattr(self.ops, name, original)
                self.case.update(backend=backend, profile_targets=[dict(module=self.ops.__name__, function=name)])
                with markers.install(self.session, self.case):
                    trace.launch(kernel)
                    getattr(self.ops, name)()
                    trace.launch(kernel)
                rows, targets, state, reason = correlate(trace.events, markers)
                self.assertEqual((len(rows), state, reason), (5, "VERIFIED", ""))
                self.assertEqual([t["kernel"] for t in targets], [kernel])
                self.assertEqual(targets[0]["host_function"], name)

    def test_correlation_conflicts_unrelated_thread_and_missing_id(self):
        for change in ("runtime", "device", "thread", "no_id", "symbol"):
            with self.subTest(change=change):
                trace = Trace()
                markers = Markers(trace.record)
                with markers._mark("decode", "triton", "known"):
                    trace.launch("known")
                launch, gpu = trace.events[-2:]
                if change == "runtime":
                    trace.events.append(dict(launch))
                elif change == "device":
                    trace.events.append(dict(gpu))
                elif change == "thread":
                    launch["tid"] += 1
                elif change == "no_id":
                    launch["args"].clear()
                else:
                    gpu["name"] = "unknown"
                rows, targets, state, reason = correlate(trace.events, markers)
                self.assertTrue(rows)
                self.assertEqual((targets, state), ([], "UNVERIFIED"))
                self.assertTrue(reason)

    def test_skip_cold_tuner_trials_keep_other_target(self):
        with self.markers._mark("one", "triton", "fused"):
            for _ in range(4):
                self.trace.launch("fused")
        with self.markers._mark("two", "triton", "combine"):
            self.trace.launch("combine")
        _, targets, state, reason = correlate(self.trace.events, self.markers)
        self.assertEqual([r["kernel"] for r in targets], ["combine"])
        self.assertEqual(state, "PARTIAL")
        self.assertIn("tuning", reason)

    def test_profile_names_follow_profiled_rounds_and_substeps_only(self):
        def scheduled(index, sub=0, profile=True):
            return dict(round=index, substep=sub, profile=profile)

        for steps, suffixes in (
            ([scheduled(0), scheduled(1, profile=False)], [""]),
            ([scheduled(3)], ["_step3"]),
            ([scheduled(0), scheduled(1)], ["_step0", "_step1"]),
            ([scheduled(0), scheduled(0, 1)], ["_sub0", "_sub1"]),
            ([scheduled(0), scheduled(2), scheduled(2, 1)], ["_step0", "_step2_sub0", "_step2_sub1"]),
        ):
            case = dict(id="r282_dspark", steps=steps)
            self.assertEqual([_profile_suffix(case, "dsv4", step) for step in steps if step["profile"]],
                             ["r282_dspark_dsv4" + suffix for suffix in suffixes])
        self.assertEqual(_profile_suffix(dict(id="r1", substeps=2), "triton", scheduled(0)), "r1_triton_sub0")

    def test_export_profile_and_raw_kernel_table_from_one_forward(self):
        calls = []
        def run():
            calls.append("forward")
            self.backend.decode_attention_fwd(123)
        def averages(group_by_input_shape):
            self.assertTrue(group_by_input_shape)
            return [NS(key="a,b" * 160, count=2, device_type="CPU", input_shapes=[[5, 2]],
                       self_cpu_time_total=3, cpu_time_total=5,
                       self_device_time_total=2, device_time_total=8)]
        self.session.bench = NS(start_profile=lambda *_a, **_k: NS(key_averages=averages),
                                stop_profile=self.trace.stop_profile)
        torch = NS(cuda=NS(synchronize=lambda: None), profiler=NS(record_function=self.trace.record))
        opts = NS(profile_prefix="test", backend="triton", profile_record_shapes=True)
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, torch=torch):
            out = profile_forward(self.session, self.case, {"round": 0, "substep": 0},
                                  run, opts, Path(folder))
            self.assertEqual(calls, ["forward"])
            self.assertEqual((out["kernels"], out["target_status"]), (3, "VERIFIED"))
            self.assertEqual(out["target_implementations"], ["triton"])
            parent = Path(out["trace"]).parent
            self.assertEqual((parent.name, Path(out["trace"]).name), ("r42_triton", "test_r42_triton.trace.json.gz"))
            self.assertTrue((parent / "kernels.csv").exists())
            self.assertFalse((parent / "kernel_summary.csv").exists())
            with open(out["profile_csv"], encoding="utf8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames), PROFILE_FIELDS)
                op, *kernels = list(reader)
            self.assertEqual(op["name"], "a,b" * 160)
            self.assertEqual(float(op["device_avg_us"]), 4)
            self.assertEqual(json.loads(op["input_shapes"]), [[5, 2]])
            self.assertEqual([k["row_kind"] for k in kernels], ["target_kernel"] * 3)
            with open(out["triton_csv"], encoding="utf8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames), TRITON_FIELDS)
                self.assertEqual([r["event_id"] for r in reader], [k["event_id"] for k in kernels])

    def test_dsv4_triton_dispatch_keeps_only_attributed_launches_without_dump(self):
        self.session.bench = NS(start_profile=lambda *_a, **_k: NS(key_averages=lambda **kw: []),
                                stop_profile=self.trace.stop_profile)
        torch = NS(cuda=NS(synchronize=lambda: None), profiler=NS(record_function=self.trace.record))
        opts = NS(profile_prefix="profile", backend="dsv4", profile_record_shapes=False)
        self.ops.triton_fp8_attention_fwd = self.original
        self.case.update(id="r282_dspark", row=282, module="dspark_body_1", phase="dspark",
                         backend="dsv4", batch=2, q_len=3, kv_len=128, history_len=66048,
                         profile_targets=[dict(module=self.ops.__name__, function="triton_fp8_attention_fwd",
                                               trace_launches=True)])
        step = dict(round=0, substep=0, query_lens=[3, 3], prefix_lens=[66045, 66046])
        def run():
            self.trace.launch("split_kernel")
            self.ops.triton_fp8_attention_fwd(123)
            self.trace.launch("combine_kernel")
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, torch=torch):
            out = profile_forward(self.session, self.case, step, run, opts, Path(folder))
            path = Path(out["triton_csv"])
            self.assertEqual(path, Path(folder).resolve() / "r282_dspark_dsv4" / "triton_kernels.csv")
            self.assertEqual(out["kernels"], 5)
            with path.open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["kernel"] for r in rows], ["split_kernel", "combine_kernel", "combine_kernel"])
            for r in rows:
                self.assertEqual((r["case_id"], r["row"], r["backend"], r["implementation"]),
                                 ("r282_dspark", "282", "dsv4", "triton"))
                self.assertEqual((r["q_len"], r["kv_len"], r["history_len"]), ("3", "128", "66048"))
                self.assertEqual(json.loads(r["actual_q_lens"]), [3, 3])
                self.assertEqual(json.loads(r["actual_kv_lens"]), [66048, 66049])
                self.assertEqual(r["host_function"], "dual_scope")
                self.assertEqual(r["logical_kernel"], r["kernel"])
                self.assertEqual(float(r["duration_us"]), 18)

    def test_confirmed_native_fa3_is_absent_from_triton_table(self):
        self.session.bench = NS(start_profile=lambda *_a, **_k: NS(key_averages=lambda **kw: []),
                                stop_profile=self.trace.stop_profile)
        torch = NS(cuda=NS(synchronize=lambda: None), profiler=NS(record_function=self.trace.record))
        opts = NS(profile_prefix="profile", backend="fa3", profile_record_shapes=False)
        self.ops.flash_attn = lambda: self.trace.launch("void flash::flash_fwd_kernel<Traits>")
        self.case.update(backend="fa3", profile_targets=[dict(module=self.ops.__name__, function="flash_attn")])
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, torch=torch):
            out = profile_forward(self.session, self.case, dict(round=1, substep=0),
                                  lambda: self.ops.flash_attn(), opts, Path(folder))
            self.assertEqual(out["target_implementations"], ["fa3"])
            with open(out["triton_csv"], encoding="utf8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames), TRITON_FIELDS)
                self.assertEqual(list(reader), [])

    def test_cpu_table_survives_missing_device_activity(self):
        def averages(**kw):
            return [NS(key="aten::add", count=1, device_type="CPU", self_cpu_time_total=5,
                       cpu_time_total=6)]
        self.session.bench = NS(start_profile=lambda *_a, **_k: NS(key_averages=averages),
                                stop_profile=self.trace.stop_profile)
        torch = NS(cuda=NS(synchronize=lambda: None), profiler=NS(record_function=self.trace.record))
        opts = NS(profile_prefix="test", backend="triton", profile_record_shapes=False)
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, torch=torch):
            out = profile_forward(self.session, self.case, {"round": 0, "substep": 0},
                                  lambda: None, opts, Path(folder))
            self.assertEqual((out["kernels"], out["target_status"]), (0, "UNVERIFIED"))
            self.assertIn("no timed device", out["target_reason"])
            self.assertFalse((Path(out["trace"]).parent / "kernel_summary.csv").exists())
            for filename in ("kernels.csv", "triton_kernels.csv"):
                with (Path(out["trace"]).parent / filename).open(encoding="utf8", newline="") as f:
                    self.assertEqual(len(list(csv.reader(f))), 1)
            with open(out["profile_csv"], encoding="utf-8", newline="") as f:
                cpu, = csv.DictReader(f)
            self.assertEqual((cpu["name"], cpu["self_cpu_time_us"]), ("aten::add", "5"))

    def test_device_percent_ignores_cpu_duplicate_and_uses_legacy_props(self):
        def averages(**kw):
            return [NS(key="cpu", device_type="CPU", self_cpu_time_total=2, cpu_time_total=8,
                       self_cuda_time_total=2, cuda_time_total=4, count=1),
                    NS(key="kernel", device_type="CUDA", self_cpu_time_total=0, cpu_time_total=0,
                       self_device_time_total=4, device_time_total=4, count=2)]
        k, cpu = profiler_rows(NS(key_averages=averages))
        self.assertEqual((k["name"], k["self_device_percent"]), ("kernel", 100.0))
        self.assertEqual((cpu["self_cpu_percent"], cpu["self_device_percent"]), (100.0, 50.0))


if __name__ == "__main__":
    unittest.main()
