"""CPU contracts for the scoped Python Triton launcher observer."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    from module_launch import LaunchProbe


class KernelInterface:
    def __getitem__(self, grid):
        return lambda *a, **kw: self.run(*a, grid=grid, warmup=False, **kw)


class JITFunction(KernelInterface):
    def __init__(self, fn):
        self.fn = fn

    def run(self, *a, grid, warmup, **kw):
        if warmup:
            return "compile"
        hook = sys.modules["triton"].knobs.runtime.launch_enter_hook
        if hook:
            hook({})
        return self.fn(*a, grid=grid, **kw)


class FastJITFunction(JITFunction):
    def run(self, *a, **kw):
        return super().run(*a, **kw)


class Heuristics(KernelInterface):
    def __init__(self, fn):
        self.fn = fn

    def run(self, *a, **kw):
        return self.fn.run(*a, heuristic=32, **kw)


class Autotuner(KernelInterface):
    def __init__(self, fn):
        self.fn, self.cold = fn, True

    def run(self, *a, **kw):
        if self.cold:
            for value in (1, 2, 4):
                self.fn.run(*a, warps=value, **kw)
            self.cold = False
        return self.fn.run(*a, warps=2, **kw)


class Hcutuner(Autotuner):
    def run(self, *a, **kw):
        import os
        if os.getenv("TRITON_HCUTUNE_COMPILE_ONLY") == "1":
            return None
        return super().run(*a, **kw)


class KernelWithConfigInterface:
    def __getitem__(self, grid):
        return lambda *a: self.run(*a, grid=grid, get_config=True, warmup=False)


class JITFunctionWithConfig(KernelWithConfigInterface):
    def __init__(self, fn):
        self.fn = fn

    def run(self, *a, **kw):
        return self.fn.run(*a, **kw)


class HookChain:
    def __init__(self):
        self.handlers = []

    def add(self, fn):
        self.handlers.append(fn)

    def remove(self, fn):
        self.handlers.remove(fn)

    def __call__(self, data):
        for fn in self.handlers:
            fn(data)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.calls, self.launches = [], []
        self.runtime = NS(launch_enter_hook=HookChain())
        triton = NS(KernelInterface=KernelInterface, knobs=NS(runtime=self.runtime))
        modules = {
            "triton": triton,
            "triton.runtime.jit": NS(KernelInterface=KernelInterface),
            "triton.runtime.autotuner": NS(Autotuner=Autotuner),
            "triton.utils.hcutuner": NS(KernelWithConfigInterface=KernelWithConfigInterface),
        }
        env = patch.dict(sys.modules, modules)
        env.start()
        self.addCleanup(env.stop)

        def _split_kernel(*args, **kwargs):
            self.calls.append((args, kwargs))
            return kwargs

        self.jit = FastJITFunction(_split_kernel)
        self.probe = LaunchProbe(lambda frame, name: self.launches.append((frame.f_code, name)))

    def test_decorated_cold_and_hot_dispatch(self):
        tuner = Hcutuner(Heuristics(self.jit))
        old = (KernelInterface.__getitem__, Hcutuner.run, FastJITFunction.run, Heuristics.run)

        def host():
            return tuner[3](1)

        with self.probe:
            self.assertEqual(host(), dict(grid=3, warps=2, heuristic=32))
            self.assertEqual(host(), dict(grid=3, warps=2, heuristic=32))
        self.assertEqual(self.launches, [(host.__code__, "_split_kernel")] * 2)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.probe.native_launches, 5)
        self.assertEqual(self.probe.limitations, [])
        self.assertEqual(self.runtime.launch_enter_hook.handlers, [])
        self.assertEqual(old, (KernelInterface.__getitem__, Hcutuner.run,
                               FastJITFunction.run, Heuristics.run))
        self.assertNotIn("__getitem__", vars(Hcutuner))

    def test_kernel_config_and_multiple_genuine_launches(self):
        configured = JITFunctionWithConfig(self.jit)

        def _combine_kernel(**kw):
            return kw

        alias = JITFunction(_combine_kernel)

        def helper():
            self.assertEqual(configured[5](12), dict(grid=5, get_config=True))
            alias[7]()
            alias[7]()

        def outer():
            helper()

        with self.probe:
            outer()
        self.assertEqual(self.launches, [(helper.__code__, name) for name in
                                        ("_split_kernel", "_combine_kernel", "_combine_kernel")])

    def test_stored_launcher_is_attributed_to_invocation(self):
        def bind():
            return self.jit[9]

        def launch(saved):
            return saved(11)

        before = bind()
        with self.probe:
            saved = bind()
            self.assertEqual(self.launches, [])
            launch(saved)
            launch(before)
        launch(saved)
        with self.probe:
            launch(saved)
        self.assertEqual(self.launches, [(launch.__code__, "_split_kernel")] * 3)
        self.assertEqual(len(self.calls), 4)

    def test_direct_run_excludes_unrelated_objects_warmup_and_compile_only(self):
        def host():
            NS(run=lambda: 7).run()
            self.assertEqual(self.jit.run(grid=(4,), warmup=True), "compile")
            with patch.dict("os.environ", {"TRITON_HCUTUNE_COMPILE_ONLY": "1"}):
                Hcutuner(self.jit)[2]()
            self.assertEqual(self.launches, [])
            return Heuristics(Autotuner(self.jit)).run(grid=(5,), warmup=False)

        with self.probe:
            self.assertEqual(host(), dict(grid=(5,), heuristic=32, warps=2))
        self.assertEqual(self.launches, [(host.__code__, "_split_kernel")])

    def test_exception_restores_original_methods_without_reporting_failed_call(self):
        def _failed(**kw):
            raise RuntimeError("could not launch")

        run, getitem = JITFunction.run, KernelInterface.__getitem__
        self.runtime.launch_enter_hook = None
        with self.assertRaisesRegex(RuntimeError, "could not launch"):
            with self.probe:
                JITFunction(_failed)[1]()
        self.assertEqual(self.launches, [])
        self.assertIs(JITFunction.run, run)
        self.assertIs(KernelInterface.__getitem__, getitem)
        self.assertIsNone(self.runtime.launch_enter_hook)
        with self.probe:
            self.jit[2]()
        self.assertEqual(self.probe.native_launches, 1)
        self.assertEqual(len(self.launches), 1)

    def test_existing_legacy_launch_hook_is_preserved(self):
        old = []
        self.runtime.launch_enter_hook = hook = old.append
        with self.probe:
            self.jit[2]()
        self.assertEqual(old, [{}])
        self.assertIs(self.runtime.launch_enter_hook, hook)
        self.assertFalse(self.probe.native_hook_available)

    def test_native_hook_marks_untracked_entries_without_inventing_hosts(self):
        seen = []
        self.runtime.launch_enter_hook.add(seen.append)
        with self.probe:
            self.assertTrue(self.probe.native_hook_available)
            self.jit[3]()
            self.runtime.launch_enter_hook({"name": "unobserved"})
        self.assertEqual(self.probe.native_launches, 2)
        self.assertEqual(self.probe.untracked_launches, 1)
        self.assertEqual(len(self.launches), 1)
        self.assertEqual(seen, [{}, {"name": "unobserved"}])
        self.assertEqual(self.runtime.launch_enter_hook.handlers, [seen.append])

    def test_hook_registration_failure_does_not_prevent_forward(self):
        class UnsupportedChain(HookChain):
            def add(self, fn):
                super().add(fn)
                raise RuntimeError("hook not available")

        self.runtime.launch_enter_hook = UnsupportedChain()
        with self.probe:
            self.assertEqual(self.jit[4](), {"grid": 4})
        self.assertEqual(len(self.launches), 1)
        self.assertFalse(self.probe.native_hook_available)
        self.assertEqual(self.runtime.launch_enter_hook.handlers, [])
        self.assertIn("hook not available", self.probe.limitations[0])

    def test_overriding_getitem_preserves_original_launch_arguments(self):
        class SpecialJIT(FastJITFunction):
            def __getitem__(self, grid):
                launch = super().__getitem__(grid)
                return lambda *a: launch(*a, saved=True)

        override = SpecialJIT(self.jit.fn)
        with self.probe:
            self.assertEqual(override[6](12), dict(grid=6, saved=True))
        self.assertEqual(self.launches, [(sys._getframe().f_code, "_split_kernel")])

    def test_cpu_without_triton_is_nonfatal(self):
        with patch.dict(sys.modules, {"triton": None}), self.probe:
            self.assertTrue(self.probe.limitations)
            self.assertEqual(self.launches, [])


if __name__ == "__main__":
    unittest.main()
