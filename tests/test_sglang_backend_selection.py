"""Host regression tests for per-module backend selection and sparse histories."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    import module_runner
    import module_worker
    from module_schedule import steps


def case(family, row=1):
    return dict(
        family=family, id=f"r{row}", phase="decode", stage="decode", row=row, targets=[row],
        module="layer", group="g1", rank=0, source="fixture.xlsx/decode_shape", derived=False,
        q_heads=2, kv_heads=1, head_dim=512, v_dim=512, hidden_size=512, dtype="bfloat16",
        kv_dtype="fp8_e4m3", kv_len=2048, q_len=1, input_len=4096, output_len=128, ops=[],
        batch=2, substeps=1, differences=[],
        native=dict(module="sglang.srt.models.fixture", class_name="Layer", source={"sha256": "abc"}),
    )


class BackendSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "decode_shape.json"
        self.enterContext(patch.object(sys, "path", [str(ASSETS), *sys.path]))
        self.enterContext(patch.dict(os.environ, DUMP_INPUTS="1"))
        os.environ.pop("PAGE_SIZE", None)
        os.environ.pop("SGLANG_ROOT", None)
        # Deliberately make class and geometry identical across families to
        # isolate grouping, independent of the memory needs of real adapters.
        self.enterContext(patch("module_schedule.estimate", return_value={"cache": 1, "weights": 1}))
        self.cfg = dict(schema=2, seed=17, stage="decode", output_len=128, notes=[], model="fixture",
                        sheet="decode_shape", workbook="fixture.xlsx", original_backends=["fa3"],
                        capture_attention=False, dump_targets=[],
                        cases=[case(f, i) for i, f in enumerate(("qwen", "glm", "v4"), start=1)])

    def args(self, *flags):
        self.config.write_text(json.dumps(self.cfg), encoding="utf-8")
        return [str(self.config), *flags]

    def dry_run(self, *flags):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(module_runner.main(self.args(*flags, "--dry-run")), 0)
        return json.loads(output.getvalue())

    def test_automatic_selection_splits_groups_and_filters_targets(self):
        self.cfg["dump_targets"] = [dict(module="example", backend=b, function=b + "_op")
                                    for b in ("triton", "fa3", "dsa", "dsv4")]
        data = self.dry_run()
        self.assertEqual(data["backend"], "mixed")
        self.assertIsNone(data["requested_backend"])
        self.assertEqual(data["initialization_count"], 3)
        self.assertEqual([g["backend"] for g in data["groups"]], ["triton", "dsa", "dsv4"])
        for group in data["groups"]:
            c, = group["cases"]
            self.assertEqual(c["targets_to_capture"], [group["backend"] + "_op"])
            self.assertIsNone(c["requested_backend"])
            self.assertTrue(c["backend_reason"])
        self.assertEqual(self.dry_run("--row", "2")["backend"], "dsa")
        self.assertEqual(self.dry_run("--row", "3")["groups"][0]["cases"][0]["page_size"], 256)

    def test_explicit_backend_is_never_replaced_or_used_for_incompatible_groups(self):
        for backend in ("triton", "fa3", "dsa", "dsv4"):
            with self.subTest(backend=backend):
                data = self.dry_run(backend)
                self.assertEqual(data, self.dry_run("--attention-backend", backend))
                self.assertEqual(data["requested_backend"], backend)
                self.assertEqual(data["backend"], backend)
                self.assertEqual(data["initialization_count"], 1)
                for group in data["groups"]:
                    c, = group["cases"]
                    self.assertEqual(c["requested_backend"], backend)
                    self.assertEqual(c["backend"], backend)
                    if c.get("unsupported_reason"):
                        self.assertEqual(c["forwards"], 0)
                        self.assertFalse(c["targets_to_capture"])
                        self.assertIn("Run sh", c["unsupported_reason"])
        for flags in (["unknown"], ["dsa", "--attention-backend", "dsv4"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                module_runner.parse(self.args(*flags))

    def test_unsupported_page_sizes_are_isolated_and_skip_without_device(self):
        data = self.dry_run("--page-size", "64")
        self.assertEqual(data["initialization_count"], 2)
        with patch("module_runner.subprocess.run") as child, redirect_stdout(io.StringIO()):
            rc = module_runner.main(self.args("--row", "3", "--page-size", "64", "--check"))
            child.assert_not_called()
        self.assertEqual(rc, 0)
        result = json.loads(next(self.root.glob("results/*/result.json")).read_bytes())
        self.assertEqual(result["counts"]["UNSUPPORTED"], 1)
        c, = result["cases"]
        self.assertEqual(c["backend"], "dsv4")
        self.assertIn("256", c["reason"])
        self.assertEqual(c["forward"], "NOT_RUN")

    def test_automatic_worker_receives_only_its_effective_backend(self):
        for worker, backend in enumerate(("triton", "dsa", "dsv4")):
            with patch.object(module_worker, "execute") as execute:
                module_runner.main(self.args("--worker", str(worker), "0", str(self.root), "--check"))
            cases, args, _ = execute.call_args.args
            self.assertEqual([c["backend"] for c in cases], [backend])
            self.assertEqual(args.backend, backend)
            self.assertIsNone(args.requested_backend)

    def test_runner_reports_survive_backend_change_filter_and_disabled_profile(self):
        from test_sglang_results import rows, trace
        with patch.object(sys, "path", [str(ASSETS.parent / "scripts"), *sys.path]):
            from verify_module import verify_reports

        self.cfg.update(directory_package=True, capture_attention=True)
        self.enterContext(patch.dict(os.environ, SGLANG_TORCH_PROFILER_DIR=str(self.root / "traces")))
        self.config = self.root / "fixture" / self.config.name
        self.config.parent.mkdir()
        for i, c in enumerate(self.cfg["cases"]):
            c.update(group=f"g{i}", public_group=7 + i)

        def worker(cmd, check):
            args, _, groups = module_runner.parse(cmd[3:])
            i, offset, directory = args.worker
            folder = Path(directory)
            c, = groups[int(i)][int(offset):]
            self.assertFalse(c["targets_to_capture"])
            self.assertEqual(bool(c["profile_targets"]), args.profile)
            module_worker.log(folder / "forwards.jsonl", dict(
                id=c["id"], latencies_ms=[2] * args.repeat))
            traces = [trace(folder, int(i), (1, "splitk", 3))] if args.profile else []
            module_worker.log(folder / "cases.jsonl", dict(
                id=c["id"], runtime_group=int(i), public_group=c["public_group"],
                backend=c["backend"], status="EXECUTED", measured_forwards=1,
                latency_ms=dict(samples=args.repeat, mean=2, median=2),
                profile="VERIFIED" if traces else "OFF", traces=traces))
            return NS(returncode=0)

        with patch("module_runner.subprocess.run", side_effect=worker), redirect_stdout(io.StringIO()):
            self.assertEqual(module_runner.main(self.args("--no-dump", "--tag", "before")), 0)
            self.assertEqual(module_runner.main(self.args("--no-dump", "fa3", "--row", "1",
                                                         "--no-profile", "--repeat", "2", "--tag", "after")), 0)
        public = self.root / "results"
        book = public / "fixture"
        files = list(self.config.parent.glob("results/*/result.json"))
        self.assertEqual(len(files), 2)
        for f in files:
            report = json.loads(f.read_bytes())
            verify_reports(f.parent, report)
            self.assertRegex(report["run_id"], r"^decode_shape-(mixed|fa3)-\d{14}$")
            self.assertEqual(report["run_id"], f.parent.name)
            trace_dir = self.root / "traces" / f.parent.name
            self.assertEqual(Path(report["traces"]), trace_dir)
            self.assertEqual(trace_dir.is_dir(), report["profile"])
            self.assertEqual((f.parent / "kernel_summary.csv").exists(), report["profile"])
            local = f.parent / "group_000" / "benchmark.csv"
            local.write_text(local.read_text(encoding="utf-8").replace(",2,2,EXECUTED", ",9,2,EXECUTED"),
                             encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "benchmark statistics mismatch"):
                verify_reports(f.parent, report)
        self.assertEqual(len(rows(public / "benchmark_summary.csv")), 4)
        self.assertEqual(len(rows(book / "kernel_summary.csv")), 3)
        history = rows(book / "group_007" / "benchmark.csv")
        self.assertEqual([(r["tag"], r["backend"], r["samples"]) for r in history],
                         [("before", "triton", "5"), ("after", "fa3", "2")])
        self.assertEqual(history[1]["target_status"], "OFF")

    def test_timestamp_reservations_never_reuse_either_tree(self):
        root, traces = self.root / "results", self.root / "profiles"
        now = datetime(2026, 12, 31, 23, 59, 58, 250000).astimezone()
        prefix = "prefill_shape_cp8-dsv4"
        old_results = root / (prefix + "-20261231235958")
        old_profile = traces / (prefix + "-20261231235959")
        for path in (old_results, old_profile):
            path.mkdir(parents=True)
            (path / "old.csv").write_bytes(b"old")
        with patch("module_runner.datetime") as clock, patch("module_runner.time.sleep") as sleep:
            clock.now.side_effect = [now + timedelta(seconds=i) for i in range(3)]
            new, timestamp = module_runner.reserve_run(root, traces, prefix)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(new.name, prefix + "-20270101000000")
        self.assertEqual(datetime.fromisoformat(timestamp), now + timedelta(seconds=2))
        self.assertEqual(set(root.iterdir()), {old_results, new})
        self.assertEqual(set(traces.iterdir()), {old_profile, traces / new.name})
        for path in (old_results, old_profile):
            self.assertEqual((path / "old.csv").read_bytes(), b"old")

    def test_shared_or_disabled_trace_directory(self):
        root = self.root / "reports"
        for trace_root in (root, None):
            with self.subTest(trace_root=trace_root):
                name = "same" if trace_root else "none"
                folder, _ = module_runner.reserve_run(root, trace_root, name)
                self.assertTrue(folder.is_dir())
                self.assertRegex(folder.name, name + r"-\d{14}$")

    def test_worker_preflight_rejection_for_check_and_execution(self):
        cuda = NS(is_available=lambda: True, mem_get_info=lambda: (2**40, 2**40),
                  OutOfMemoryError=MemoryError)
        for flags in (["--check"], []):
            args, _, groups = module_runner.parse(self.args("--row", "2", *flags))
            with (patch.dict(sys.modules, torch=NS(cuda=cuda)),
                  patch("module_native.preflight", side_effect=NotImplementedError("missing DSA")) as pre,
                  patch("module_sglang.Session") as session,
                  redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
                module_worker.execute(groups[0], args, self.root)
                pre.assert_called_once_with("dsa")
                session.assert_not_called()
        for line in (self.root / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            self.assertEqual(result["status"], "UNSUPPORTED")
            self.assertEqual(result["backend"], "dsa")
            self.assertEqual(result["forward"], "NOT_RUN")

    def test_sparse_history_exceeds_index_width_and_grows_per_request(self):
        for family, depth, width in (("glm", 131584, 2048), ("glm", 66048, 2048), ("v4", 131584, 128)):
            c = case(family)
            c.update(phase="target_verify", q_len=4, draft_tokens=3, history_len=depth, kv_len=width)
            first, second = steps(c, 2, 17)
            self.assertEqual(first["prefix_lens"], [depth - 4] * 2)
            self.assertEqual(second["prefix_lens"], [depth - 3] * 2)
            self.assertEqual(second["prefix_lens"], second["position_lens"])
            c.update(phase="prefill", chunks=[dict(position_lens=[depth], prefix_lens=[0],
                                                   query_lens=[6656])])
            self.assertEqual(next(steps(c, 1, 17))["prefix_lens"], [depth])

    def test_native_sampling_targets_and_v4_import_environment(self):
        self.cfg.update(capture_attention=True)
        plan = self.dry_run()
        names = [group["cases"][0]["targets_to_capture"] for group in plan["groups"]]
        self.assertIn("decode_attention_fwd", names[0])
        self.assertIn("flash_mla_with_kvcache", names[1])
        self.assertIn("flash_mla_with_kvcache", names[2])
        os.environ.pop("SGLANG_OPT_FP8_WO_A_GEMM", None)
        args, _, groups = module_runner.parse(self.args("--row", "3", "--check"))
        cuda = NS(is_available=lambda: True, mem_get_info=lambda: (2**40, 2**40),
                  OutOfMemoryError=MemoryError)

        def preflight(backend):
            self.assertEqual(backend, "dsv4")
            self.assertEqual(os.environ.get("SGLANG_OPT_FP8_WO_A_GEMM"), "0")
            raise NotImplementedError("fixture")

        with (patch.dict(sys.modules, torch=NS(cuda=cuda)),
              patch("module_native.preflight", side_effect=preflight) as pre,
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            module_worker.execute(groups[0], args, self.root)
            pre.assert_called_once_with("dsv4")
        self.assertEqual(json.loads((self.root / "cases.jsonl").read_text())["status"], "UNSUPPORTED")

    def test_v4_observation_handles_hyperconnections_and_padded_q(self):
        c = case("v4")
        c["native"].update(params=dict(hc_mult=4), compress_ratio=4)
        q = dict(shape=[2, 64, 512], dtype="torch.bfloat16")
        kv = dict(shape=[2, 512], dtype="torch.bfloat16")
        step = dict(query_lens=[1, 1])
        for saved in (True, False):
            observed = {"attention": [q] + [kv if saved else None] * 2, "save_kv_cache": saved,
                        "shared_kv": True, "compress_ratio": 4}
            s = NS(metadata={"observed": observed})
            result = module_worker._observe(c, step, NS(shape=[2, 4, 512]), s)
            self.assertEqual(result["query_head_padding"], 62)
        with self.assertRaisesRegex(RuntimeError, "module output"):
            module_worker._observe(c, step, NS(shape=[2, 512]), s)


if __name__ == "__main__":
    unittest.main()
