"""Exercise the actual worker lifecycle and launcher binding without an accelerator."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    from module_capture import Capture
    from module_worker import _run_case
    from module_replay import metadata


class KernelInterface:
    def __init__(self, name):
        self.__name__ = name

    def __getitem__(self, grid):
        return lambda x: self.run(x, grid=grid, warmup=False)

    def run(self, x, grid=None, warmup=False):
        return x


class CaptureHosts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.host, self.backend = ModuleType("toy_host"), ModuleType("toy_attention")
        modules = {"toy_host": self.host, "toy_attention": self.backend,
                   "triton": NS(KernelInterface=KernelInterface),
                   "tritonx.replay": NS(get_func_name=lambda fn: fn.__name__,
                                        _compute_inputs_sha256=lambda arguments: f'{arguments["x"]:012x}')}
        self.enter(patch.dict(sys.modules, modules))
        self.enter(patch("module_capture._load_dumper", return_value=self.dump_inputs))
        self.host.split = KernelInterface("split")
        self.host.combine = KernelInterface("combine")
        self.host.mode = "split"
        exec("""
def a(x):
    def run_kernel():
        return split[(1,)](x)
    if mode == "fallback":
        return b(x)
    if mode == "opaque":
        return x
    out = run_kernel()
    if mode == "split":
        combine[(1,)](out)
        combine[(1,)](out)
    return out

def b(x):
    return combine.run(x, grid=(1,), warmup=False)
""", vars(self.host))
        exec("""
from toy_host import a as first, b as second
def attention(route, x):
    if "a" in route:
        first(x)
    if "b" in route:
        second(x)
    return x
""", vars(self.backend))
        self.orig = self.host.a
        self.scope = dict(module="toy_attention", function="attention", trace_launches=True,
                          sampling="power_of_2")
        self.case = dict(id="draft.86", module="block", row=86, phase="draft_decode",
                         targets_to_capture=[self.scope], backend="triton")
        self.writes = []
        self.cap = Capture([self.scope], self.root, "decode")
        self.cap.install()
        self.addCleanup(self.cap.close)

    def enter(self, ctx):
        ctx.start()
        self.addCleanup(ctx.stop)

    def dump_inputs(self, fn, **options):
        def wrapped(x):
            path = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs"
            path.mkdir(exist_ok=True)
            pt = path / f"{fn.__name__}-{x:012x}.pt"
            if not pt.exists():
                self.writes.append(fn.__name__)
                pt.write_text(str(x), encoding="ascii")
            return fn(x)
        return wrapped

    def step(self, number, route, x=4):
        with self.cap.measure(self.case, dict(round=number - 1, substep=0)):
            self.backend.attention(route, x)

    def test_cached_pt_never_reuses_old_kernel_evidence(self):
        with self.cap.discover(self.case):
            self.backend.attention("a", 4)
        self.step(1, "a")
        self.step(2, "a")
        self.host.mode = "one"
        self.step(4, "a")
        self.host.mode = "opaque"
        self.step(8, "a")
        first, second, third, fourth = self.cap.records
        self.assertEqual(first["kernels"], ["split", "combine", "combine"])
        self.assertTrue(first["kernels_verified"])
        self.assertEqual(second["path"], first["path"])
        self.assertFalse(second["new"])
        self.assertEqual(third["path"], first["path"])
        self.assertEqual(third["kernels"], ["split"])
        self.assertFalse(fourth["kernels_verified"])
        self.assertTrue(fourth["kernel_verification_reason"])
        self.assertEqual(fourth["kernels"], [])
        self.assertEqual([r["replay_match"] for r in self.cap.records], [True, True, False, False])
        self.assertEqual(len(list(self.root.rglob("*.pt"))), 1)
        self.assertEqual(self.writes, ["a"])
        for record in self.cap.records:
            sidecar = metadata(Path(record["path"]))
            self.assertEqual(sidecar["kernels"], first["kernels"])
            self.assertEqual(record["host_function"], "a")

    def test_nested_fallback_alias_and_outside_scope(self):
        with self.cap.discover(self.case):
            self.backend.attention("ab", 2)
        self.host.mode = "fallback"
        with self.cap.measure(self.case, dict(round=0, substep=0)):
            self.host.b(73)  # outside attention
            self.backend.attention("a", 4)
        record, = self.cap.records
        self.assertEqual(record["target"], "toy_host:b")
        self.assertEqual(record["launch_scope"], "toy_attention:attention")
        self.assertEqual(record["kernels"], ["combine"])
        self.assertIs(self.backend.first, self.orig)
        self.assertEqual([p.name for p in self.root.rglob("*.pt")], ["b-000000000004.pt"])

    def test_public_grouped_and_normal_share_the_same_private_reduce(self):
        self.host.split.__name__ = "_fwd_grouped_kernel_stage1"
        self.host.combine.__name__ = "_fwd_kernel_stage2"
        exec("""
def _decode_grouped_att_m_fwd(x):
    def run_kernel():
        return split[(1,)](x)
    return run_kernel()

def _make_launcher(kernel):
    def run_reduce(x):
        return kernel.run(x)
    return run_reduce

# An exported closure still depends on the enclosing invocation.
run_reduce = _make_launcher(combine)

def _reduce(x):
    return run_reduce(x)

def _decode_softmax_reducev_fwd(x):
    return _reduce(x)

def decode_attention_fwd_grouped(x):
    _decode_grouped_att_m_fwd(x)
    return _decode_softmax_reducev_fwd(x)

def decode_attention_fwd_normal(x):
    return _decode_softmax_reducev_fwd(x)

def decode_attention_fwd(x):
    if mode == "grouped":
        return decode_attention_fwd_grouped(x)
    return decode_attention_fwd_normal(x)
""", vars(self.host))
        self.backend.first = self.host.decode_attention_fwd
        self.scope["host_candidates"] = [dict(module="toy_host", function=name)
                                         for name in ("_reduce", "run_reduce")]
        with self.cap.discover(self.case):
            for mode in ("grouped", "normal"):
                self.host.mode = mode
                self.backend.attention("a", 3)
        self.assertFalse(self.writes)
        for i, mode in enumerate(("grouped", "normal"), 1):
            self.host.mode = mode
            self.step(i, "a")
        grouped, normal = self.cap.records
        self.assertEqual(self.writes, ["decode_attention_fwd_grouped", "decode_attention_fwd_normal"])
        self.assertEqual(grouped["target"], "toy_host:decode_attention_fwd_grouped")
        self.assertEqual(grouped["kernels"], ["_fwd_grouped_kernel_stage1", "_fwd_kernel_stage2"])
        self.assertEqual(normal["target"], "toy_host:decode_attention_fwd_normal")
        self.assertEqual(normal["kernels"], ["_fwd_kernel_stage2"])
        for record in self.cap.records:
            self.assertTrue(record["kernels_verified"])
            self.assertEqual(metadata(Path(record["path"]))["host_policy"], "nearest_public")

    def test_decorated_public_host_with_alias_and_explicit_private_target(self):
        exec("""
from functools import wraps
def _decorate(fn):
    @wraps(fn)
    def wrapped(x):
        return fn(x)
    return wrapped

def _private(x):
    return split[1](x)

@_decorate
def public(x):
    return _private(x)
""", vars(self.host))
        self.backend.first = original = self.host.public
        self.cap.close()
        targets = self.case["targets_to_capture"] + [
            dict(module="toy_host", function="_private", sampling="all")]
        self.case["targets_to_capture"] = targets
        self.cap = Capture(targets, self.root, "decode")
        self.cap.install()
        self.addCleanup(self.cap.close)
        with self.cap.discover(self.case):
            self.backend.attention("a", 3)
        self.step(1, "a")
        private, public = self.cap.records
        self.assertEqual(private["target"], "toy_host:_private")
        self.assertNotIn("host_function", private)
        self.assertEqual((public["host_function"], public["kernels"]), ("public", ["split"]))
        self.assertIs(self.backend.first, original)
        self.assertIs(self.host.public, original)

    def test_private_only_scope_never_escapes_to_runner(self):
        self.cap.close()
        exec("""
def _private(x):
    return split[1](x)

def runner(x):
    return _private(x)
""", vars(self.host))
        self.scope.update(module="toy_host", function="_private")
        self.cap = Capture([self.scope], self.root, "decode")
        self.cap.install()
        self.addCleanup(self.cap.close)
        with self.cap.discover(self.case):
            self.host.runner(1)
        with self.assertRaisesRegex(RuntimeError, "No replayable host"):
            with self.cap.measure(self.case, dict(round=0, substep=0)):
                self.host.runner(2)
        self.assertFalse(self.writes)

    def test_alias_root_resolves_defining_function(self):
        self.cap.close()
        self.scope.update(function="first")
        self.cap = Capture([self.scope], self.root, "decode")
        self.cap.install()
        self.addCleanup(self.cap.close)
        with self.cap.discover(self.case):
            self.backend.first(1)
        with self.cap.measure(self.case, dict(round=0, substep=0)):
            self.backend.first(2)
        sample, = self.cap.records
        self.assertEqual(sample["target"], "toy_host:a")
        self.assertEqual(sample["launch_scope"], "toy_attention:first")
        self.assertEqual(sample["kernels"], ["split", "combine", "combine"])

    def test_sync_error_does_not_commit_or_consume_first_hit(self):
        with self.cap.discover(self.case):
            self.backend.attention("a", 5)
        old = KernelInterface.__getitem__
        with self.assertRaisesRegex(RuntimeError, "sync"):
            with self.cap.measure(self.case, dict(round=2, substep=0)):
                self.backend.attention("a", 5)
                raise RuntimeError("sync")
        self.assertIs(self.host.a, self.orig)
        self.assertIs(self.backend.first, self.orig)
        self.assertIs(KernelInterface.__getitem__, old)
        self.assertFalse(self.cap.records)
        self.assertFalse(list(self.root.rglob("*.pt")))
        self.step(3, "a")
        self.assertEqual(self.cap.records[0]["sampling_reason"], "first_hit")

    def test_late_branch_retry_is_bounded(self):
        self.step(1, "a")
        self.assertEqual(self.cap.missed, {"toy_host:a"})
        with self.assertRaisesRegex(RuntimeError, "Unstable launch path"):
            with self.cap.measure(self.case, dict(round=0, substep=0), only=self.cap.missed):
                self.backend.attention("b", 4)
        self.assertFalse(self.cap.records)
        self.assertIs(self.backend.first, self.orig)

    def test_new_import_alias_is_rebound_on_retry(self):
        with self.cap.discover(self.case):
            self.backend.attention("a", 1)
        self.backend.rebound = self.host.a
        self.backend.first = lambda x: self.backend.rebound(x)
        self.step(1, "a")
        self.assertEqual(self.cap.missed, {"toy_host:a"})
        with self.cap.measure(self.case, dict(round=0, substep=0), only=self.cap.missed):
            self.backend.attention("a", 4)
        self.assertEqual(self.cap.records[0]["host_function"], "a")
        self.assertIs(self.backend.rebound, self.orig)

    def test_checked_candidates_work_when_no_launch_hook_is_available(self):
        self.scope["host_candidates"] = [dict(module="toy_host", function="a",
                                              aliases=["toy_attention"])]
        with patch.dict(sys.modules, triton=NS()):
            check = self.cap.check_launchers(self.case)
            self.assertEqual(check["available_host_candidates"], ["toy_host:a"])
            self.assertFalse(check["executed"])
            self.assertTrue(check["limitations"])
            self.assertFalse(self.writes)
            self.step(1, "a")
        sample, = self.cap.records
        self.assertFalse(sample["kernels_verified"])
        self.assertEqual(sample["kernels"], [])
        self.assertTrue(sample["kernel_verification_reason"])
        self.assertTrue(Path(sample["path"]).exists())

    def test_explicit_leaf_and_automatic_scope_share_a_single_dump(self):
        self.cap.close()
        targets = self.case["targets_to_capture"] + [
            dict(module="toy_host", function="b", sampling="all")]
        self.case["targets_to_capture"] = targets
        self.cap = Capture(targets, self.root, "decode")
        self.cap.install()
        self.addCleanup(self.cap.close)
        self.host.mode = "fallback"
        with self.cap.discover(self.case):
            self.backend.attention("a", 4)
        self.step(1, "a")
        self.step(3, "b", x=5)
        self.assertEqual(self.writes, ["b", "b"])
        self.assertEqual([s["sampling_reason"] for s in self.cap.records], ["all", "all"])

    def test_scope_can_be_its_own_host(self):
        self.cap.close()
        self.scope.update(module="toy_host", function="a")
        self.cap = Capture([self.scope], self.root, "decode")
        self.cap.install()
        self.addCleanup(self.cap.close)
        with self.cap.discover(self.case):
            self.host.a(4)
        with self.cap.measure(self.case, dict(round=0, substep=0)):
            self.host.a(4)
        sample, = self.cap.records
        self.assertEqual(sample["target"], "toy_host:a")
        self.assertEqual(sample["kernels"], ["split", "combine", "combine"])

    def worker(self, routes, warmup=1):
        steps = [dict(round=i, substep=0, measure=True, profile=i == 0,
                      query_lens=[1, 1], prefix_lens=[i, i]) for i in range(len(routes))]
        case = dict(self.case, rank=0, targets=[86], source="fixture", differences=[], steps=steps,
                    hidden_size=8, dtype="bfloat16", q_heads=2, kv_heads=1, head_dim=4, v_dim=4,
                    logical_shapes=[[2, 2, 4]], logical_dtypes=["BF16"])
        observed = {"attention": [{"shape": [2, h, 4], "dtype": "torch.bfloat16"} for h in (2, 1, 1)]}
        self.passes, self.resets = [], []
        original = KernelInterface.__getitem__

        def prepare(case, step):
            i = step["round"]
            state = {"dirty": True}

            def run():
                self.assertFalse(state["dirty"])
                state["dirty"] = True
                tracing = KernelInterface.__getitem__ is not original
                self.passes.append((i, tracing, self.cap._current is not None))
                self.backend.attention(routes[i], i)
                return NS(shape=(2, 8))

            run.restore = lambda: state.update(dirty=False)
            run.snapshot_rng = lambda: lambda: self.resets.append(i)
            return run

        def profile(session, case, step, run, args, path):
            self.assertIs(KernelInterface.__getitem__, original)
            run()
            return {"kernels": 1}

        session = NS(metadata={"observed": observed}, prepare=prepare)
        args = NS(backend="triton", warmup=warmup, repeat=3, trace_dir=self.root)
        torch = NS(cuda=NS(synchronize=lambda: None))
        result = {}
        with patch.dict(sys.modules, torch=torch), patch("module_worker.profile_forward", profile):
            _run_case(session, self.cap, case, args, self.root, result)
        self.assertEqual(result["status"], "EXECUTED")
        self.assertEqual(result["latency_ms"]["samples"], 3 * len(routes))
        self.assertEqual(len(result["traces"]), 1)
        self.assertEqual(result["capture"], "VERIFIED")
        self.assertTrue(result["kernels_verified"])
        self.assertIs(self.backend.first, self.orig)
        return [json.loads(line) for line in (self.root / "forwards.jsonl").read_text().splitlines()]

    def test_new_host_on_non_power_of_two_round(self):
        records = self.worker("aababaab")
        self.assertEqual([(r["host_function"], r["decode_step"]) for r in self.cap.records],
                         [("a", 1), ("a", 2), ("b", 3), ("a", 4), ("b", 8)])
        self.assertEqual(records[2]["retry_hosts"], ["toy_host:b"])
        self.assertEqual(self.resets, [2])
        self.assertEqual(sum(not traced for _, traced, _ in self.passes), 25)
        self.assertEqual(sum(active for _, _, active in self.passes), 9)
        self.assertEqual(self.passes[0], (0, True, False))
        self.assertEqual(self.writes, ["a", "a", "b", "a", "b"])

    def test_power_of_two_retry_skips_already_captured_host(self):
        self.worker(["a", "a", "a", "ab"])
        self.assertEqual(self.writes, ["a", "a", "a", "b"])
        self.assertEqual(self.resets, [3])

    def test_zero_warmup_discovers_only_during_dump(self):
        self.worker("aa", warmup=0)
        self.assertEqual(self.resets, [0])
        self.assertEqual(self.passes[0], (0, False, False))
        self.assertEqual(len(self.passes), 10)

    def test_stable_forward_counts(self):
        self.worker("a" * 8)
        self.assertEqual(len(self.passes), 1 + 24 + 1 + 8)
        self.assertEqual(len(self.writes), 4)
        self.assertFalse(self.resets)


if __name__ == "__main__":
    unittest.main()
