import contextlib
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-deploy/scripts"
sys.path.insert(0, str(SCRIPTS))
import correctness_check as checker
import run_deploy as runner
sys.path.pop(0)


def encode(plan):
    return (json.dumps(plan, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()


GPU = "gfx938_cu72"
OPTIONS = {"num_warps": 1, "num_stages": 1, "BLOCK_N": 64}
CONFIG = f"configs/grouped_kernel-device={GPU}.json"


def fixture(candidates=("merged",)):
    # 'shared' must pass both comparisons. Old-only runs use a default config.
    plan = {"id": "decode-1", "old": {"old": {"batch": 4}, "shared": {"batch": 512}},
            "new": {"shared": {"batch": 512}}, "candidates": list(candidates), "files": {},
            "routes": {"dispatched": {"old": ["grouped_kernel"], "shared": ["grouped_kernel"]}},
            "configs": {f"{d}/{CONFIG}": {"key": OPTIONS}
                        for d in ["source", "baseline", *("candidates/" + c for c in candidates)]}}
    rows = []
    for (candidate, control, name), spec in runner._pairs(plan):
        old = name == "old"
        step = {"kernel": "grouped_kernel", "key": "default" if old else "key",
                "options": None if old else OPTIONS, "block_n": 64, "fused": True, "trusted": True}
        sample = {"correctness": "passed", "rows": spec["batch"], "max_abs_error": 0.001,
                  "route": [step], "p50_us": [100, 100, 100]}
        rows.append({"candidate": candidate, "reference": control, "case": name,
                     "control": deepcopy(sample), "trial": deepcopy(sample)})
    return plan, {"schema_version": 1, "id": plan["id"], "run_id": "a" * 32,
                  "deploy_sha256": hashlib.sha256(encode(plan)).hexdigest(),
                  "environment": {"device": "BW1100", "label": GPU, "torch": "2", "triton": "3",
                                  "runtime": "ROCm"},
                  "protocol": dict(runner.PROTOCOL), "measurements": rows}


class DeployRunnerTests(unittest.TestCase):
    def test_legacy_replay_config_and_dual_root_conflict(self):
        path = "source/" + CONFIG.replace("configs/", "config/")
        raw = encode({"config": {"key": OPTIONS}})
        self.assertEqual(runner.configs(None, {path: raw}), {path: {"key": OPTIONS}})
        with self.assertRaisesRegex(ValueError, "Conflicting configuration directories"):
            runner.configs(None, {path: raw, f"source/configs/other-device={GPU}.json": raw})

    def test_median_rounds_and_boundaries(self):
        for first, extra, accept in ((101, [], True), (102, [], False), (102, [104, 105], False),
                                     (103, [103, 103], True), (103.01, [104, 104], False),
                                     (104, [], False), (104, [101, 101], True), (105, [], False)):
            with self.subTest(first=first, extra=extra):
                plan, result = fixture()
                row = result["measurements"][0]
                row["control"]["p50_us"] = [100] * (len(extra) + 3)
                row["trial"]["p50_us"] = [1, first, 110] + extra
                self.assertEqual(bool(runner.decide(plan, result)["winner"]), accept)

    def test_merged_first_and_no_offsets(self):
        plan, result = fixture(("dispatched", "merged"))
        for row in result["measurements"]:
            if row["candidate"] == "dispatched":
                row["trial"]["p50_us"] = [10] * 3
        self.assertEqual(runner.decide(plan, result)["winner"], "merged")
        result["measurements"][-1]["error"] = "failed compile"
        self.assertEqual(runner.decide(plan, result)["winner"], "dispatched")
        result["measurements"][0]["trial"]["p50_us"] = [110] * 3
        result["decision"] = {"winner": "merged"}
        self.assertIsNone(runner.decide(plan, result)["winner"])

    def test_overlapping_case_must_pass_both_controls(self):
        for index in (1, 2):
            plan, result = fixture()
            result["measurements"][index]["trial"]["p50_us"] = [105] * 3
            self.assertIsNone(runner.decide(plan, result)["winner"])
            result["measurements"].pop(index)
            self.assertIsNone(runner.decide(plan, result)["winner"])

    def test_malformed_or_incomparable_results_do_not_promote(self):
        plan, result = fixture()
        self.assertIsNone(runner.decide(plan, {})["winner"])
        for change in (lambda r: r.update(deploy_sha256="d" * 64),
                       lambda r: r["environment"].update(label="gfx938_cu64"),
                       lambda r: r["protocol"].update(warmup_ms=2),
                       lambda r: r["measurements"].append(r["measurements"][1]),
                       lambda r: r["measurements"][0]["control"].update(correctness="failed"),
                       lambda r: r["measurements"][2]["trial"].update(rows=8),
                       lambda r: r["measurements"][2]["trial"].update(route=[]),
                       lambda r: r["measurements"][2]["control"]["route"][0].update(options=None),
                       lambda r: r["measurements"][2]["trial"]["route"][0].update(key="wrong"),
                       lambda r: r["measurements"][2]["trial"]["route"][0].update(block_n=32),
                       lambda r: r["measurements"][2]["trial"].update(p50_us=[100, 0, 100]),
                       lambda r: r["measurements"][2]["control"].update(p50_us=[1, float("nan"), 1])):
            corrupt = deepcopy(result)
            change(corrupt)
            self.assertIsNone(runner.decide(plan, corrupt)["winner"])

    def test_dispatch_table_and_config_hit(self):
        plan, result = fixture(("dispatched",))
        result["measurements"][0]["trial"]["route"][0]["kernel"] = "other"
        self.assertIsNone(runner.decide(plan, result)["winner"])
        plan, result = fixture()
        result["measurements"][2]["trial"]["route"][0].update(key="fallback", options=None)
        self.assertIsNone(runner.decide(plan, result)["winner"])

    def test_merged_requires_an_explicit_route_for_algorithm_changes(self):
        plan, result = fixture()
        result["measurements"][0]["trial"]["route"][0]["kernel"] = "replacement_kernel"
        self.assertIsNone(runner.decide(plan, result)["winner"])
        plan["routes"]["merged"] = {"old": ["replacement_kernel"], "shared": ["grouped_kernel"]}
        result["deploy_sha256"] = hashlib.sha256(encode(plan)).hexdigest()
        self.assertEqual(runner.decide(plan, result)["winner"], "merged")

    def test_interleaved_timing(self):
        for duration, count in ((101, 3), (102, 5), (104, 5), (105, 3)):
            order = []
            with patch.object(runner, "_time", lambda fn: fn()):
                timings = runner.alternate(lambda: order.append("A") or 100,
                                           lambda: order.append("B") or duration)
            self.assertEqual(timings, [[100] * count, [duration] * count])
            self.assertEqual("".join(order), "ABBAABBAAB"[:2 * count])

    def test_launch_probe_records_selected_options_and_restores_module(self):
        class Kernel:
            def __call__(self):
                raise AssertionError()

            def __getitem__(self, grid):
                return lambda **kwargs: None

        kernel = Kernel()
        lookup = lambda kernel, key: OPTIONS
        module = SimpleNamespace(_get_config=lookup, grouped_kernel=kernel)

        def infer(**inputs):
            options = module._get_config("grouped_kernel", "key")
            module.grouped_kernel[(1,)](**options, FUSE_SINGLE_SPLIT=True)

        module.entry = infer
        route = checker.observe(module, "entry", {})
        self.assertEqual(route[0]["options"], OPTIONS)
        self.assertIs(module.grouped_kernel, kernel)
        self.assertIs(module._get_config, lookup)
        module.entry = lambda: module.grouped_kernel[(1,)]()
        with self.assertRaisesRegex(ValueError, "without a config"):
            checker.observe(module, "entry", {})
        self.assertIs(module.grouped_kernel, kernel)

    def test_case_defaults_and_page_contract(self):
        @dataclass
        class Case:
            batch: int = 2
            kv_splits: int = 1
            Lk: int = 64
            sm_scale: float | None = None
            context: tuple = (2, 1)

        slot_ids = [64, 65, 0]
        inputs = {"q": SimpleNamespace(shape=(2,)), "page_size": 64, "max_kv_splits": 1,
                  "kv_indptr": SimpleNamespace(diff=lambda: SimpleNamespace(tolist=lambda: [2, 1]),
                                               tolist=lambda: [0, 2, 3]),
                  "num_kv_splits": SimpleNamespace(tolist=lambda: [1, 1]),
                  "kv_indices": SimpleNamespace(tolist=lambda: slot_ids),
                  "k_buffer": SimpleNamespace(shape=(2,)), "v_buffer": SimpleNamespace(shape=(2,))}
        bench = SimpleNamespace(CASES={"x": Case()}, make_inputs=lambda *a, **kw: inputs)
        spec = {"batch": 2, "kv_splits": 1, "Lk": 64, "sm_scale": 0.125, "context": [2, 1]}
        checker.verify_pages(checker.make_inputs(bench, "x", spec, "cuda"))
        slot_ids[1] = 66
        with self.assertRaisesRegex(ValueError, "contiguous"):
            checker.verify_pages(inputs)

    def test_pair_uses_identical_inputs_and_independent_all_rows_oracle(self):
        calls, checks = [], []
        case = {"layout": "hnd", "batch": 512}

        class Output:
            shape = (512, 32, 128)

            def fill_(self, value):
                self.value = value

            def float(self):
                return self

            def __sub__(self, expected):
                return SimpleNamespace(abs=lambda: SimpleNamespace(
                    max=lambda: SimpleNamespace(item=lambda: abs(self.value - expected))))

        class Kernel:
            def __call__(self):
                raise AssertionError()

            def __getitem__(self, grid):
                return lambda o, **kwargs: o.fill_(3.0)

        module = SimpleNamespace(grouped_kernel=Kernel(), _get_config=lambda *a: OPTIONS)

        def infer(**inputs):
            calls.append(inputs["q"])
            cfg = module._get_config("grouped_kernel", "key")
            module.grouped_kernel[(1,)](inputs["o"], **cfg, FUSE_SINGLE_SPLIT=True)

        module.infer = infer
        inputs = {"q": SimpleNamespace(device="cuda", dtype="bf16"), "o": Output()}
        oracle = SimpleNamespace(reference_attention=lambda inputs, **kw: checks.append(kw) or 3.0)
        candidate_bench = SimpleNamespace()
        operators = {("source", "bench_op"): oracle, ("merged", "bench_op"): candidate_bench,
                     ("merged", "op"): module, ("baseline", "op"): module}
        torch = SimpleNamespace(
            cuda=SimpleNamespace(synchronize=lambda device: None), bfloat16="bf16",
            isfinite=lambda x: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)),
            testing=SimpleNamespace(assert_close=lambda actual, expected, **kw: self.assertEqual(actual.value, expected)),
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"torch": torch}))
            stack.enter_context(patch.object(runner.os, "environ", dict(runner.os.environ)))
            stack.enter_context(patch.object(checker, "load_module",
                                             lambda path, stem, namespace: operators[path.name, stem]))
            build = stack.enter_context(patch.object(checker, "make_inputs", return_value=inputs))
            stack.enter_context(patch.object(runner, "_time", lambda fn: fn() or 100))
            pair = runner._measure(Path("."), {"stem": "op", "entry": "infer"},
                                   ("merged", "baseline", "x"), case, "cuda", "run")
            build.assert_called_once_with(candidate_bench, "x", case, "cuda")
        self.assertEqual(checks, [dict(sample_count=0, block_n=64)] * 2)
        self.assertEqual(calls, [inputs["q"]] * 8)
        self.assertEqual(pair["trial"]["rows"], case["batch"])
        self.assertEqual(pair["control"]["p50_us"], [100] * 3)

    def test_return_zip_binds_inputs_and_detects_changes(self):
        plan, evidence = fixture()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            for name, config in plan["configs"].items():
                path = root / name
                path.parent.mkdir(parents=True)
                raw = encode({"config": config, "path": {}})
                path.write_bytes(raw)
                plan["files"][name] = hashlib.sha256(raw).hexdigest()
            self.assertEqual(runner.configs(root, plan["files"]), plan["configs"])
            (root / "deploy.json").write_bytes(encode(plan))

            def record(root, plan, results, device):
                results.update(environment=evidence["environment"], measurements=evidence["measurements"])

            with patch.object(runner, "_execute", record):
                self.assertEqual(runner.run(root)["decision"]["winner"], "merged")
            with ZipFile(root / "decode-1-return.zip") as archive:
                self.assertEqual(archive.namelist(), ["results.json"])
                result = json.loads(archive.read("results.json"))
                self.assertEqual(runner.decide(plan, result)["winner"], "merged")
            path.write_bytes(b"{}")
            with patch.object(runner, "_execute") as execute:
                self.assertIsNone(runner.run(root)["decision"]["winner"])
                execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
