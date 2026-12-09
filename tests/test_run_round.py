import contextlib
import csv
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "kernel-optimize" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import run_round


class RoundRunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cases = [self.root / "baseline", *(self.root / "candidates" / name
                       for name in ("z-single", "full_opts", "a-single"))]
        for case in self.cases:
            case.mkdir(parents=True)
            (case / "prof.sh").touch()

    @staticmethod
    def benchmark(root, report, rows):
        path = root / "perf_out" / root.stem / f"{root.stem}-{report}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)

    def read_summary(self, path):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            self.assertEqual(rows.fieldnames, ["benchmark", "case", "triton", "speedup"])
            return list(rows)

    def test_default_only_benchmarks_baseline_and_profiles_full_opts(self):
        calls = []

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            calls.append((cwd.name, command))
            self.benchmark(cwd, "common", [["triton"], [10 if cwd.name == "baseline" else 5]])

        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            data = self.read_summary(run_round.run_round(self.root))

        self.assertEqual(calls, [("baseline", ["bash", "prof.sh", "--bench-only"]),
                                 ("full_opts", ["bash", "prof.sh"])])
        self.assertEqual([(row["case"], row["speedup"]) for row in data], [("baseline", "1"), ("full_opts", "2")])

    def test_opt_in_hbm_runs_first_and_links_fresh_baseline_once(self):
        calls = []
        profile_run = self.cases[0] / "output/profile-run.json"
        device = {"device": {"index": 1, "arch": "gfx938"}, "runtime": {"backend": "hip"}}
        run = {"run_id": "a" * 32, "build_id": "b" * 12, "environment": device}
        report = dict(device, read=1250, write=1100)
        (self.cases[0] / "prof.sh").write_text("export HIP_VISIBLE_DEVICES='1,2'\n", encoding="utf-8")

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            if command[:2] == ["bash", "-c"]:
                calls.append("hbm")
                self.assertEqual(cwd, self.cases[0])
                self.assertEqual(command[2:4], ['exec python "$@"', "kernelfde-hbm"])
                self.assertEqual(Path(command[4]).name, "hbm_bandwidth.py")
                self.assertEqual(command[5], "--output")
                self.assertEqual(len(command), 7)
                self.assertFalse(profile_run.exists())
                self.assertEqual(env["HIP_VISIBLE_DEVICES"], "1,2")
                self.assertNotIn("KERNELFDE_COMPARISON_RUN_ID", env)
                Path(command[6]).write_text(json.dumps(report), encoding="utf-8")
                return
            calls.append(cwd.name)
            self.benchmark(cwd, "common", [["triton"], [10]])
            if cwd == self.cases[0]:
                profile_run.parent.mkdir()
                profile_run.write_text(json.dumps(run), encoding="utf-8")

        diagnostics = io.StringIO()
        with (patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "0", "KERNELFDE_COMPARISON_RUN_ID": "old"}),
              patch.object(run_round.subprocess, "run", side_effect=fake_run),
              patch.object(sys, "argv", ["run_round.py", "--all-candidates", "--hbm-bandwidth", str(self.root)]),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(diagnostics)):
            self.assertEqual(run_round.main(), 0)

        self.assertEqual(calls, ["hbm", "baseline", "a-single", "z-single", "full_opts"])
        reports = list(self.root.glob("hbm_bandwidth_*.json"))
        self.assertEqual(len(reports), 1)
        self.assertEqual(json.loads(reports[0].read_bytes()),
                         dict(report, baseline_run_id=run["run_id"], baseline_build_id=run["build_id"]))
        self.assertIn("HBM bandwidth report:", diagnostics.getvalue())
        data = self.read_summary(next((self.root / "candidates").glob("optimize_summary_*.csv")))
        self.assertEqual([row["case"] for row in data], ["baseline", "a-single", "z-single", "full_opts"])

    def test_hbm_failure_still_runs_baseline_and_candidates(self):
        calls = []

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            if command[:2] == ["bash", "-c"]:
                calls.append("hbm")
                raise subprocess.CalledProcessError(2, command)
            calls.append(cwd.name)
            self.benchmark(cwd, "common", [["triton"], [10 if cwd.name == "baseline" else 5]])

        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(diagnostics)):
            data = self.read_summary(run_round.run_round(self.root, hbm_bandwidth=True))

        self.assertEqual(calls, ["hbm", "baseline", "full_opts"])
        self.assertIn("HBM bandwidth:", diagnostics.getvalue())
        self.assertIn("returned non-zero", diagnostics.getvalue())
        self.assertEqual(data[-1]["speedup"], "2")
        self.assertEqual(list(self.root.glob("hbm_bandwidth_*.json")), [])

    def test_hbm_report_stays_unlinked_when_baseline_metadata_is_stale_or_mismatched(self):
        profile_run = self.cases[0] / "output/profile-run.json"
        profile_run.parent.mkdir()
        measured = {"device": {"index": 1}, "runtime": {"backend": "hip"}}
        profile_run.write_text(json.dumps({"run_id": "a" * 32, "build_id": "b" * 12, "environment": measured}),
                               encoding="utf-8")
        for fresh in (False, True):
            with self.subTest(fresh=fresh):
                reports = []

                def fake_run(command, *, cwd, check, env, stdout, stderr):
                    if command[:2] == ["bash", "-c"]:
                        report = Path(command[-1])
                        report.write_text(json.dumps(measured), encoding="utf-8")
                        reports.append(report)
                        return
                    self.benchmark(cwd, "common", [["triton"], [10 if cwd.name == "baseline" else 5]])
                    if cwd == self.cases[0] and fresh:
                        mismatched = dict(measured, device={"index": 0})
                        profile_run.write_text(json.dumps({"run_id": "c" * 32, "build_id": "b" * 12,
                                                           "environment": mismatched}), encoding="utf-8")

                diagnostics = io.StringIO()
                with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
                      contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(diagnostics)):
                    data = self.read_summary(run_round.run_round(self.root, hbm_bandwidth=True))

                self.assertEqual(len(reports), 1)
                self.assertEqual(json.loads(reports[0].read_bytes()), measured)
                self.assertIn("Could not link report", diagnostics.getvalue())
                self.assertIn("Measured device differs" if fresh else "no fresh same-round", diagnostics.getvalue())
                self.assertEqual(data[-1]["speedup"], "2")

    def test_single_candidate_round_can_run_with_all_candidates(self):
        for case in self.cases[1:3]:
            (case / "prof.sh").unlink()
            case.rmdir()

        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run") as command,
              patch.object(sys, "argv", ["run_round.py", str(self.root)]), contextlib.redirect_stderr(diagnostics)):
            self.assertEqual(run_round.main(), 1)
            command.assert_not_called()
        self.assertIn("Missing default candidate", diagnostics.getvalue())
        self.assertIn("--all-candidates", diagnostics.getvalue())

        calls = []

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            calls.append((cwd.name, command))
            self.benchmark(cwd, "common", [["triton"], [10]])

        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              patch.object(sys, "argv", ["run_round.py", "--all-candidates", str(self.root)]),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(run_round.main(), 0)
        self.assertEqual(calls, [("baseline", ["bash", "prof.sh", "--bench-only"]),
                                 ("a-single", ["bash", "prof.sh"])])

    def test_round_matches_workloads_and_reports_every_duration(self):
        calls = []
        terminal = io.StringIO()
        diagnostics = io.StringIO()

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            expected_command = ["bash", "prof.sh", "--bench-only"] if cwd.name == "baseline" else ["bash", "prof.sh"]
            self.assertEqual(command, expected_command)
            self.assertTrue(check)
            self.assertIs(stdout, diagnostics)
            self.assertEqual(stderr, subprocess.STDOUT)
            print("Profiling subprocess output", file=stdout)
            calls.append(cwd.name)
            rows = [[f"{cwd.stem}-short", 4000, 10], [f"{cwd.stem}-long", 6000, 11]]
            if cwd.name != "baseline":
                rows = [[f"{cwd.stem}-long", 7600, 14], [f"{cwd.stem}-short", 1000, 15]]
            self.benchmark(cwd, "cases", [["case", "triton", "torch"], *rows])
            self.benchmark(cwd, "extra", [["triton", "unit"],
                                           [2000, "µs"] if cwd.name == "baseline" else ["1", "ms"]])

        for case in self.cases:
            self.benchmark(case, "stale", [["triton"], [1]])
        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(diagnostics)):
            summary = run_round.run_round(self.root, all_candidates=True)

        self.assertEqual(calls, ["baseline", "a-single", "z-single", "full_opts"])
        self.assertTrue(summary.name.startswith("optimize_summary_"))
        data = self.read_summary(summary)
        self.assertEqual(len(data), 12)
        self.assertEqual({row["benchmark"] for row in data}, {"cases#1", "cases#2", "extra"})
        short = next(row for row in data if row["case"] == "a-single" and row["benchmark"] == "cases#2")
        self.assertEqual((short["triton"], short["speedup"]), ("1000", "4"))
        converted = next(row for row in data if row["case"] == "full_opts" and row["benchmark"] == "extra")
        self.assertEqual(converted["triton"], "1")
        self.assertEqual(Decimal(converted["speedup"]), 2)
        table = terminal.getvalue().splitlines()
        self.assertEqual(table[0], "benchmark | case | triton | speedup")
        self.assertEqual(len(table), len(data) + 1)
        self.assertIn("cases#2 | a-single | 1000 | 4", table)
        self.assertIn("cases#1 | a-single | 7600 | 0.789473684211", table)
        self.assertIn("Profiling subprocess output", diagnostics.getvalue())

    def test_unchanged_benchmark_file_is_not_reused(self):
        self.benchmark(self.cases[0], "old", [["triton"], [100]])
        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run") as command, contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(diagnostics)):
            data = self.read_summary(run_round.run_round(self.root, all_candidates=True))
        self.assertEqual(command.call_count, 4)
        self.assertEqual(diagnostics.getvalue().count("no fresh benchmark CSV"), 4)
        self.assertTrue(all(row["benchmark"] == row["triton"] == row["speedup"] == "" for row in data))

    def test_same_round_candidates_get_the_completed_baseline_run_id(self):
        run_id = "a" * 32
        (self.cases[-1] / "profile-manifest.json").write_text(
            '{"comparison_run_id":"same-round"}', encoding="utf-8",
        )
        calls = {}

        def fake_run(_command, *, cwd, check, env, stdout, stderr):
            calls[cwd.name] = env
            self.benchmark(cwd, "common", [["triton"], [100]])
            if cwd.name == "baseline":
                (cwd / "output").mkdir()
                (cwd / "output/profile-run.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")

        with (patch.dict(os.environ, {"KERNELFDE_COMPARISON_RUN_ID": "c" * 32}),
              patch.object(run_round.subprocess, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO())):
            run_round.run_round(self.root, all_candidates=True)

        self.assertEqual(calls["a-single"]["KERNELFDE_COMPARISON_RUN_ID"], run_id)
        self.assertTrue(all("KERNELFDE_COMPARISON_RUN_ID" not in calls[name]
                            for name in ("baseline", "z-single", "full_opts")))

    def test_different_workload_is_not_compared_by_position(self):
        def fake_run(_command, *, cwd, check, env, stdout, stderr):
            self.benchmark(cwd, "matrix", [["shape", "triton"],
                                            [256 if cwd.name == "a-single" else 128, 10]])

        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(diagnostics)):
            data = self.read_summary(run_round.run_round(self.root, all_candidates=True))
        self.assertEqual([row["case"] for row in data], ["baseline", "a-single", "z-single", "full_opts"])
        self.assertEqual((data[1]["benchmark"], data[1]["triton"], data[1]["speedup"]), ("", "", ""))
        self.assertIn("Benchmark rows differ for a-single", diagnostics.getvalue())
        self.assertEqual(data[-1]["speedup"], "1")

    def test_failure_discards_warmup_benchmark_and_continues(self):
        calls = []

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            calls.append(cwd.name)
            self.benchmark(cwd, "common", [["triton"], [10 if cwd.name == "baseline" else 5]])
            if cwd.name == "a-single":
                raise subprocess.CalledProcessError(3, command)

        terminal = io.StringIO()
        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              patch.object(sys, "argv", ["run_round.py", str(self.root), "--all-candidates"]),
              contextlib.redirect_stdout(terminal),
              contextlib.redirect_stderr(diagnostics)):
            self.assertEqual(run_round.main(), 0)
        data = self.read_summary(next((self.root / "candidates").glob("optimize_summary_*.csv")))
        self.assertEqual(calls, ["baseline", "a-single", "z-single", "full_opts"])
        self.assertEqual((data[1]["benchmark"], data[1]["triton"], data[1]["speedup"]), ("", "", ""))
        self.assertIn("exit status 3", diagnostics.getvalue())
        self.assertIn("Summary:", diagnostics.getvalue())
        self.assertEqual((data[-1]["triton"], data[-1]["speedup"]), ("5", "2"))
        table = terminal.getvalue().splitlines()
        self.assertEqual(table[0], "benchmark | case | triton | speedup")
        self.assertEqual(len(table), 5)
        self.assertIn("- | a-single | - | -", table)
        self.assertIn("common | full_opts | 5 | 2", table)

    def test_bad_unit_discards_every_row_for_that_candidate(self):
        def fake_run(_command, *, cwd, check, env, stdout, stderr):
            last_unit = "unknown" if cwd.name == "a-single" else "us"
            self.benchmark(cwd, "matrix", [["shape", "triton", "unit"], [64, 10, "us"], [128, 10, last_unit]])

        terminal = io.StringIO()
        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(diagnostics)):
            data = self.read_summary(run_round.run_round(self.root, all_candidates=True))
        failed = [row for row in data if row["case"] == "a-single"]
        self.assertEqual(len(failed), 1)
        self.assertEqual((failed[0]["benchmark"], failed[0]["triton"], failed[0]["speedup"]), ("", "", ""))
        self.assertIn("Incompatible benchmark units", diagnostics.getvalue())
        self.assertNotIn("matrix#1 | a-single", terminal.getvalue())
        self.assertEqual([row["triton"] for row in data if row["case"] == "full_opts"], ["10", "10"])

    def test_stale_metadata_blocks_only_same_round_comparisons(self):
        (self.cases[-1] / "profile-manifest.json").write_text(
            '{"comparison_run_id":"same-round"}', encoding="utf-8",
        )
        (self.cases[0] / "output").mkdir()
        (self.cases[0] / "output/profile-run.json").write_text(json.dumps({"run_id": "b" * 32}), encoding="utf-8")
        calls = []

        def fake_run(_command, *, cwd, check, env, stdout, stderr):
            calls.append(cwd.name)
            self.assertNotIn("KERNELFDE_COMPARISON_RUN_ID", env)
            self.benchmark(cwd, "common", [["triton"], [10]])

        diagnostics = io.StringIO()
        with (patch.dict(os.environ, {"KERNELFDE_COMPARISON_RUN_ID": "c" * 32}),
              patch.object(run_round.subprocess, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(diagnostics)):
            data = self.read_summary(run_round.run_round(self.root, all_candidates=True))

        self.assertEqual(calls, ["baseline", "a-single", "z-single", "full_opts"])
        self.assertEqual((data[0]["triton"], data[0]["speedup"]), ("10", "1"))
        self.assertEqual((data[1]["triton"], data[1]["speedup"]), ("10", ""))
        self.assertIn("no fresh same-round baseline metadata", diagnostics.getvalue())
        self.assertTrue(all(row["speedup"] == "1" for row in data[2:]))

    def test_failed_baseline_still_reports_successful_raw_durations(self):
        (self.cases[-1] / "profile-manifest.json").write_text(
            '{"comparison_run_id":"same-round"}', encoding="utf-8",
        )
        calls = []

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            calls.append(cwd.name)
            self.assertNotIn("KERNELFDE_COMPARISON_RUN_ID", env)
            self.benchmark(cwd, "common", [["triton"], [12]])
            if cwd.name == "baseline":
                raise subprocess.CalledProcessError(2, command)

        with patch.object(run_round.subprocess, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
            data = self.read_summary(run_round.run_round(self.root, all_candidates=True))
        self.assertEqual(calls, ["baseline", "a-single", "z-single", "full_opts"])
        self.assertEqual((data[0]["benchmark"], data[0]["triton"], data[0]["speedup"]), ("", "", ""))
        for row in data[1:]:
            self.assertEqual((row["benchmark"], row["triton"], row["speedup"]), ("common", "12", ""))

    def test_all_profiles_can_fail_and_cli_still_writes_summary(self):
        failure = subprocess.CalledProcessError(3, ["bash", "prof.sh"])
        with (patch.object(run_round.subprocess, "run", side_effect=failure) as command,
              patch.object(sys, "argv", ["run_round.py", str(self.root), "--all-candidates"]),
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(run_round.main(), 0)
        self.assertEqual(command.call_count, 4)
        data = self.read_summary(next((self.root / "candidates").glob("optimize_summary_*.csv")))
        self.assertEqual([row["case"] for row in data], ["baseline", "a-single", "z-single", "full_opts"])
        self.assertTrue(all(row["benchmark"] == row["triton"] == row["speedup"] == "" for row in data))

    def test_missing_script_and_invalid_manifest_do_not_block_other_cases(self):
        (self.cases[-1] / "prof.sh").unlink()
        (self.cases[1] / "profile-manifest.json").write_text("[]", encoding="utf-8")
        calls = []

        def fake_run(_command, *, cwd, check, env, stdout, stderr):
            calls.append(cwd.name)
            self.benchmark(cwd, "common", [["triton"], [8]])

        diagnostics = io.StringIO()
        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(diagnostics)):
            data = self.read_summary(run_round.run_round(self.root, all_candidates=True))
        self.assertEqual(calls, ["baseline", "full_opts"])
        self.assertIn("Missing profiling entry", diagnostics.getvalue())
        self.assertIn("Expected a JSON object", diagnostics.getvalue())
        self.assertEqual((data[1]["triton"], data[2]["triton"], data[-1]["triton"]), ("", "", "8"))

    def test_missing_round_structure_stays_fatal(self):
        with (patch.object(sys, "argv", ["run_round.py", str(self.root / "nonexistent")]),
              contextlib.redirect_stderr(io.StringIO()) as terminal):
            self.assertEqual(run_round.main(), 1)
        self.assertIn("Missing candidates directory", terminal.getvalue())

        (self.cases[0] / "prof.sh").unlink()
        self.cases[0].rmdir()
        with (patch.object(sys, "argv", ["run_round.py", str(self.root)]),
              contextlib.redirect_stderr(io.StringIO()) as terminal):
            self.assertEqual(run_round.main(), 1)
        self.assertIn("Missing baseline directory", terminal.getvalue())


class ReturnArchiveTests(unittest.TestCase):
    def test_cli_archives_round_results_and_keeps_only_one_pt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "kernel-round"
            baseline_pt = root / "baseline/inputs/record.pt"
            candidate_pt = root / "candidates/full_opts/inputs/record.pt"
            baseline_pt.parent.mkdir(parents=True)
            candidate_pt.parent.mkdir(parents=True)
            baseline_pt.write_bytes(b"recorded input")
            target = "../../../baseline/inputs/record.pt"
            try:
                candidate_pt.symlink_to(target)
            except OSError:
                candidate_pt.hardlink_to(baseline_pt)
            outcome = root / "candidates/optimize_summary_test.csv"
            outcome.write_text("benchmark,case,triton,speedup\n", encoding="utf-8")
            hbm = root / "hbm_bandwidth_test.json"
            hbm.write_text('{"read": 1250}', encoding="utf-8")
            destination = root / f"{root.name}-return.tar.gz"
            destination.write_bytes(b"previous return")
            (root / "previous-name-return.tar.gz").write_bytes(b"return before a directory rename")

            diagnostics = io.StringIO()
            with (patch.object(run_round, "run_round", return_value=outcome),
                  patch.object(sys, "argv", ["run_round.py", str(root)]),
                  contextlib.redirect_stderr(diagnostics)):
                self.assertEqual(run_round.main(), 0)

            self.assertIn(str(destination), diagnostics.getvalue())
            with tarfile.open(destination) as bundle:
                names = bundle.getnames()
                self.assertIn(f"{root.name}/{outcome.relative_to(root).as_posix()}", names)
                self.assertIn(f"{root.name}/{hbm.name}", names)
                self.assertFalse(any("-return.tar.gz" in name for name in names))
                original = bundle.getmember(f"{root.name}/baseline/inputs/record.pt")
                candidate = bundle.getmember(f"{root.name}/candidates/full_opts/inputs/record.pt")
                self.assertTrue(original.isfile())
                self.assertTrue(candidate.issym() or candidate.islnk())
                self.assertEqual(candidate.linkname, target if candidate.issym() else original.name)

    def test_write_failure_preserves_previous_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / f"{root.name}-return.tar.gz"
            destination.write_bytes(b"previous return")

            with (patch.object(run_round.tarfile, "open", side_effect=OSError("cannot compress")),
                  self.assertRaisesRegex(OSError, "cannot compress")):
                run_round._archive_return(root)

            self.assertEqual(destination.read_bytes(), b"previous return")
            self.assertEqual(list(root.iterdir()), [destination])


if __name__ == "__main__":
    unittest.main()
