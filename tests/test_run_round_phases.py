import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "kernel-optimize" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import run_round


ROUND_ID = "d68003c5d066-20261209110000"
CONFIG_NAME = "k-device=gfx938_cu72.json"
CONFIG_KEY = "(123,)"
CONFIG = {"BLOCK_N": 64, "num_warps": 4}
DEVICE = {"arch": "gfx938", "compute_units": 72}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, separators=(",", ":")).encode()
    path.write_bytes(data)
    return sha(data)


class PhasedRoundTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.candidates = self.root / f"{ROUND_ID}-candidates"
        self.final = self.root / f"{ROUND_ID}-final"
        self.baseline = self.candidates / "baseline"
        self.pt = b"frozen replay input"

    def create_case(self, path, *, pinned, legacy=False, with_inference_config=False,
                    parent_manifest=None, comparison_run=None):
        path.mkdir(parents=True)
        (path / "prof.sh").touch()
        required = []
        metadata = {}
        if pinned or with_inference_config:
            config_directory = "frozen_configs" if legacy else "configs"
            path_config = f"{config_directory}/{CONFIG_NAME}"
            config_sha = write_json(path / path_config, {"config": {CONFIG_KEY: CONFIG}})
            required.append({"path": path_config, "sha256": config_sha, "role": "runtime"})
            if pinned and not legacy:
                metadata["fixed_config_dir"] = config_directory
        return write_json(path / "profile-manifest.json", {
            "schema_version": 1, "operator": "op", "entry": "op", "pt_path": "inputs/record.pt",
            "pt_sha256": sha(self.pt), "parent_manifest_sha256": parent_manifest,
            "build_sha256": sha(path.name.encode()), "code_sha256": sha((path.name + "-code").encode()),
            "git_commit": sha(path.name.encode())[:40],
            "comparison_run_id": comparison_run, "proposal_id": None, "required_files": required, **metadata,
        })

    def make_candidates(self, *names, legacy=False, tune=()):
        baseline_sha = self.create_case(self.baseline, pinned=True, legacy=legacy)
        cases = {"baseline": self.baseline}
        for name in names:
            cases[name] = self.candidates / "candidates" / name
            self.create_case(cases[name], pinned=True, legacy=legacy,
                             parent_manifest=baseline_sha, comparison_run="same-round")
        descriptor = {"schema_version": 1, "round_id": ROUND_ID, "phase": "candidates", "candidates": list(names)}
        if not legacy:
            path = f"configs/{CONFIG_NAME}"
            descriptor.update(
                case_modes={name: "tune" if name in tune else "native" for name in cases},
                case_commits={name: sha(name.encode())[:40] for name in cases},
                config_checks={name: {"device": DEVICE, "hits": [
                    {"kernel": "k", "key": CONFIG_KEY, "path": path, "sha256": sha((case / path).read_bytes())},
                ]} for name, case in cases.items() if name not in tune},
            )
        write_json(self.candidates / "round.json", descriptor)

    def make_benchmark_round(self, *names, **options):
        self.candidates = self.root / ROUND_ID
        self.baseline = self.candidates / "baseline"
        self.make_candidates(*names, **options)
        descriptor = self.candidates / "round.json"
        write_json(descriptor, dict(json.loads(descriptor.read_bytes()), phase="round", fixed_module="op",
                                    proposal_commits={name: sha(name.encode())[:40] for name in names}))

    def simulate(self, root, options, *, cli=False, profile_level=None, profile_option="-p", profile_failures=()):
        calls = []
        descriptor = json.loads((root / "round.json").read_bytes())
        checker = descriptor.get("checker")
        staged = descriptor["phase"] == "round"

        def dispatch_output(cwd, run_id, mode, count, coverage):
            dispatch = "output/dispatch_summary.csv"
            (cwd / dispatch).write_text("Dispatch id,Kernel,XCD,Duration [ms]\n" + "".join(
                f"{idx},k,0,0.12\n" for idx in range(count)
            ), encoding="utf-8")
            write_json(cwd / "output/dispatch-coverage.json", {
                "schema_version": 1, "run_id": run_id, "mode": coverage,
                "tuning_mode": "native" if mode == "native" else "tuned", "kernels": [] if coverage == "all" else ["k"],
                "trace_paths": ["output/sample.perf"], "dispatch_summaries": [dispatch],
            })

        def fake_run(command, *, cwd, check, env, stdout, stderr):
            if command[:2] == ["bash", "-c"] and checker:
                calls.append(f"check:{cwd.name}")
                self.assertEqual(Path(command[4]), root / "correctness_check.py")
                self.assertEqual(Path(command[5]), cwd)
                self.assertEqual(env["KERNELFDE_CORRECTNESS_COMPARISON"], str(self.baseline))
                self.assertEqual(env["KERNELFDE_CORRECTNESS_PROFILE_RUN"], str(cwd / "output/profile-run.json"))
                self.assertEqual(env["KERNELFDE_CORRECTNESS_MODE"], "native")
                self.assertEqual(env["KERNELFDE_CORRECTNESS_RUN_ID"], sha(cwd.name.encode())[32:])
                self.assertEqual(env["HIP_VISIBLE_DEVICES"], "1,2")
                self.assertEqual(env["SGLANG_KV_LAYOUT_HCU_FA"], "true")
                status = options[cwd.name][3]
                stdout.write(f"reference check {status}\n")
                return subprocess.CompletedProcess(command, 0 if status == "passed" else 1)
            modes = json.loads((root / "round.json").read_bytes()).get("case_modes", {})
            mode = modes.get(cwd.name, "native")
            run_id = sha(cwd.name.encode())[32:]
            timings, count, coverage, correctness = options[cwd.name]
            if staged and command[2] in ("--profile-only", "--discard-benchmark-cache"):
                self.assertEqual(command, ["bash", "prof.sh", command[2], run_id])
                action = "profile" if command[2] == "--profile-only" else "discard"
                calls.append(f"{action}:{cwd.name}")
                if action == "profile":
                    if cwd.name in profile_failures:
                        raise subprocess.CalledProcessError(2, command)
                    dispatch_output(cwd, run_id, mode, count, coverage)
                return
            self.assertEqual(command, ["bash", "prof.sh", "--benchmark"] if staged else ["bash", "prof.sh"])
            self.assertNotIn("KERNELFDE_XPROF_ALL_KERNELS", env)
            calls.append(f"benchmark:{cwd.name}" if staged else cwd.name)
            if timings is None:
                raise subprocess.CalledProcessError(1, command)
            manifest_path = cwd / "profile-manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            env_data = {"device": DEVICE, "runtime": {"backend": "hip"}}
            if staged:
                env_data["extra"] = {"tuning_mode": "native" if mode == "native" else "tuned"}
            effective_configs = []
            if mode == "tune":
                config_path = f"output/configs/{CONFIG_NAME}"
                config_sha = write_json(cwd / config_path, {"config": {CONFIG_KEY: CONFIG}})
                effective_configs.append({"path": config_path, "sha256": config_sha})
            if cwd.name != "baseline":
                baseline_failed = "baseline" in options and options["baseline"][0] is None
                self.assertEqual(env.get(run_round.COMPARISON_RUN_ENV),
                                 None if baseline_failed else sha(b"baseline")[32:])
            keys = ("operator", "entry", "pt_sha256", "code_sha256", "build_sha256", "proposal_id")
            write_json(cwd / "output/profile-run.json", {
                "schema_version": 1, "run_id": run_id, "manifest_sha256": sha(manifest_path.read_bytes()),
                **{key: manifest[key] for key in keys}, "comparison_run_id": env.get(run_round.COMPARISON_RUN_ENV),
                "effective_configs": effective_configs, "environment": env_data,
            })
            if not staged:
                dispatch_output(cwd, run_id, mode, count, coverage)
            if correctness is not None and not checker:
                (cwd / "output/check.log").write_text(f"actual reference check {correctness}\n", encoding="utf-8")
                write_json(cwd / "output/correctness.json", {
                    "status": correctness, "evidence": "output/check.log", "run_id": run_id,
                    **{key: manifest[key] for key in ("pt_sha256", "build_sha256")},
                })
            path = cwd / "perf_out" / cwd.name / "bench.csv"
            path.parent.mkdir(parents=True)
            path.write_text("shape,triton,unit\n" + "".join(f"{idx},{duration},us\n" for idx, duration in enumerate(timings)),
                            encoding="utf-8")

        with (patch.object(run_round.subprocess, "run", side_effect=fake_run),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            if cli:
                flags = [profile_option, str(profile_level)] if profile_level is not None else []
                with patch.object(sys, "argv", ["run_round.py", str(root), *flags]):
                    self.assertEqual(run_round.main(), 0)
            else:
                settings = {} if profile_level is None else {"profile_level": profile_level}
                run_round.run_round(root, **settings)
        return calls

    def test_candidate_gates_and_evidence_verification(self):
        options = {
            "baseline": ([100, 200], 3, "all", "passed"),
            "threshold": ([97, 204], 3, "filtered", "passed"),
            "below": ([97.01, 200], 3, "all", "passed"),
            "removal": ([101, 204], 2, "all", "passed"),
            "regression": ([97, 204.01], 2, "all", "passed"),
            "filtered": ([97.01, 200], 1, "filtered", "passed"),
            "unchecked": ([50, 100], 1, "all", None),
            "incorrect": ([50, 100], 1, "all", "failed"),
            "error": (None, 0, "all", None),
        }
        self.make_candidates(*(list(options)[1:]))
        self.assertEqual(self.simulate(self.candidates, options), list(options))
        decisions = run_round.candidate_decisions(self.candidates)
        self.assertEqual({name: row["status"] for name, row in decisions.items()}, {
            "threshold": "accepted", "below": "rejected", "removal": "accepted", "regression": "rejected",
            "filtered": "pending", "unchecked": "pending", "incorrect": "rejected", "error": "rejected",
        })
        self.assertEqual(decisions["removal"]["dispatch_counts"], {"baseline": 3, "candidate": 2})
        candidate = self.candidates / "candidates/threshold"
        (candidate / "perf_out/threshold/bench.csv").write_text("triton\n0.1\n", encoding="utf-8")
        self.assertEqual(run_round.load_round_results(self.candidates)["cases"]["threshold"]["status"], "invalid")
        self.assertFalse(run_round.candidate_decisions(self.candidates)["threshold"]["eligible"])

    def test_native_authoring_checks_and_tune_candidate_are_evaluated_after_device_replay(self):
        self.make_candidates("native", "fallback", "wrong-device", "missing-key", tune=("fallback",))
        descriptor = self.candidates / "round.json"
        plan = json.loads(descriptor.read_bytes())
        plan["config_checks"]["wrong-device"]["device"] = dict(DEVICE, compute_units=64)
        plan["config_checks"]["missing-key"]["hits"][0]["key"] = "(0,)"
        write_json(descriptor, plan)
        options = {name: ([100 if name == "baseline" else 90], 2, "all", "passed") for name in (
            "baseline", "native", "fallback", "wrong-device", "missing-key",
        )}
        self.assertEqual(self.simulate(self.candidates, options), list(options))
        results = json.loads((self.candidates / "round-results.json").read_bytes())["cases"]
        self.assertEqual({name: row["status"] for name, row in results.items()}, dict.fromkeys(options, "success"))
        self.assertFalse((self.baseline / "output/configs").exists())
        decisions = run_round.candidate_decisions(self.candidates)
        self.assertEqual({name: row["status"] for name, row in decisions.items()}, {
            "native": "accepted", "fallback": "accepted", "wrong-device": "pending", "missing-key": "pending",
        })
        self.assertEqual(decisions["fallback"]["comparison_mode"], "native")
        self.assertEqual(decisions["fallback"]["mode"], "tune")
        self.assertIn("different device", decisions["wrong-device"]["reasons"][0])
        self.assertIn("missing", decisions["missing-key"]["reasons"][0])
        changed = self.candidates / "candidates/native/configs" / CONFIG_NAME
        changed.write_bytes(changed.read_bytes() + b"\n")
        self.assertEqual(run_round.candidate_decisions(self.candidates)["native"]["status"], "pending")

    def test_return_zip_canonicalizes_shared_pt_and_keeps_fresh_evidence(self):
        self.make_candidates("one")
        for root in (self.baseline, self.candidates / "candidates/one"):
            (root / "inputs").mkdir()
            (root / "inputs/record.pt").write_bytes(self.pt)
        self.simulate(self.candidates, {"baseline": ([100], 2, "all", "passed"),
                                        "one": ([90], 2, "all", "passed")}, cli=True)
        archive = self.candidates / f"{self.candidates.name}-return.zip"
        with zipfile.ZipFile(archive) as contents:
            names = contents.namelist()
            candidate = contents.getinfo(f"{self.candidates.name}/candidates/one/inputs/record.pt")
            self.assertTrue(stat.S_ISLNK(candidate.external_attr >> 16))
            self.assertEqual(contents.read(candidate), b"../../../baseline/inputs/record.pt")
            self.assertIn(f"{self.candidates.name}/round-results.json", names)
            self.assertNotIn(f"{self.candidates.name}/{archive.name}", names)
            self.assertIn(f"{self.candidates.name}/baseline/configs/{CONFIG_NAME}", names)
            self.assertIn(f"{self.candidates.name}/candidates/one/configs/{CONFIG_NAME}", names)
            self.assertFalse(any(name.endswith("/fixed_profile.py") for name in names))

    def test_legacy_inventory_verifies_original_paths_and_rejects_mixed_roots(self):
        path = f"config/{CONFIG_NAME}"
        digest = write_json(self.baseline / path, {"config": {CONFIG_KEY: CONFIG}})
        file = {"path": path, "role": "runtime", "sha256": digest}
        manifest = {"fixed_config_dir": "config", "required_files": [file]}
        self.assertEqual(run_round._sealed_config_inventory(self.baseline, manifest), {path: digest})
        with self.assertRaisesRegex(ValueError, "differs from the sealed inventory"):
            run_round._manifest_configs(dict(manifest, fixed_config_dir="configs"))
        manifest["required_files"].append(dict(file, path=f"configs/{CONFIG_NAME}"))
        with self.assertRaisesRegex(ValueError, "differs from the sealed inventory"):
            run_round._manifest_configs(manifest)

    def test_legacy_phase_without_a_build_time_witness_cannot_qualify(self):
        self.make_candidates("one", legacy=True)
        self.simulate(self.candidates, {"baseline": ([100], 2, "all", "passed"),
                                        "one": ([90], 2, "all", "passed")})
        self.assertEqual(run_round.candidate_decisions(self.candidates)["one"]["status"], "pending")

    def test_packaged_correctness_checks_bind_to_the_measured_run(self):
        self.make_candidates("one", "two")
        descriptor = self.candidates / "round.json"
        write_json(descriptor, dict(json.loads(descriptor.read_bytes()), checker=["python", "correctness_check.py"]))
        (self.candidates / "correctness_check.py").touch()
        for case in (self.baseline, self.candidates / "candidates/one", self.candidates / "candidates/two"):
            (case / "prof.sh").write_text("export HIP_VISIBLE_DEVICES='1,2'\nexport SGLANG_KV_LAYOUT_HCU_FA=true\n"
                                         'export TRITON_CACHE_DIR="$cache_dir"\n', encoding="utf-8")
        calls = self.simulate(self.candidates, {"baseline": ([100], 2, "all", "passed"),
                                               "one": ([90], 2, "all", "failed"),
                                               "two": ([80], 2, "all", "passed")})
        self.assertEqual(calls, ["baseline", "check:baseline", "one", "check:one", "two", "check:two"])
        decisions = run_round.candidate_decisions(self.candidates)
        self.assertEqual([row["status"] for row in decisions.values()], ["rejected", "accepted"])
        evidence = self.candidates / "candidates/one/output/correctness.json"
        self.assertEqual(json.loads(evidence.read_bytes())["run_id"], sha(b"one")[32:])

    def test_final_only_executes_final_and_accepts_manual_same_run_checks(self):
        self.make_candidates("one")
        self.simulate(self.candidates, {"baseline": ([100], 2, "all", "passed"),
                                        "one": ([90], 2, "all", "passed")})
        write_json(self.final / "round.json", {"schema_version": 1, "round_id": ROUND_ID,
                                              "phase": "final", "candidates": [], "case_modes": {"final": "tune"},
                                              "case_commits": {"final": sha(b"final")[:40]}})
        run_round.copy_baseline_comparison(self.candidates, self.final / "comparison")
        self.create_case(self.final / "final", pinned=False, with_inference_config=True,
                         comparison_run=sha(b"baseline")[32:])
        self.assertEqual(self.simulate(self.final, {"final": ([97], 2, "filtered", None)}, cli=True), ["final"])
        self.assertEqual(run_round.final_decision(self.final)["status"], "pending")
        workspace = self.final / "final"
        run = json.loads((workspace / "output/profile-run.json").read_bytes())
        (workspace / "output/reference.log").write_text("Reference and edge cases passed.\n", encoding="utf-8")
        evidence = {"status": "passed", "evidence": "output/reference.log",
                    **{key: run[key] for key in ("run_id", "build_sha256", "pt_sha256")}}
        write_json(workspace / "output/correctness.json", dict(evidence, run_id="0" * 32))
        self.assertEqual(run_round.final_decision(self.final)["status"], "pending")
        write_json(workspace / "output/correctness.json", evidence)
        self.assertTrue(run_round.final_decision(self.final)["eligible"])
        self.assertTrue((self.final / f"{self.final.name}-return.zip").is_file())

    def test_default_profiles_only_best_comparable_correct_candidate(self):
        self.make_benchmark_round("slight", "threshold", "second", "winner", "tie", "regressed",
                                  "unmatched", "unchecked", "incorrect", tune=("winner",))
        options = {
            "baseline": ([100, 200], 3, "all", "passed"),
            "slight": ([99.9, 200], 3, "all", "passed"),
            "threshold": ([97, 200], 3, "all", "passed"),
            "second": ([96.99, 200], 3, "all", "passed"),
            "winner": ([90, 195], 3, "all", "passed"),
            "tie": ([90, 195], 3, "all", "passed"),
            "regressed": ([90, 201], 2, "all", "passed"),
            "unmatched": ([20], 1, "all", "passed"),
            "unchecked": ([50, 100], 1, "all", None),
            "incorrect": ([40, 100], 1, "all", "failed"),
        }
        calls = self.simulate(self.candidates, options, profile_failures=("winner",))
        self.assertEqual(calls[:len(options)], [f"benchmark:{name}" for name in options])
        self.assertEqual([call for call in calls if call.startswith("profile:")], ["profile:winner"])
        results = run_round.load_round_results(self.candidates)
        self.assertEqual(results["baseline_git_commit"], sha(b"baseline")[:40])
        self.assertEqual(results["baseline_run_id"], sha(b"baseline")[32:])
        self.assertEqual(results["cases"]["winner"]["profiling"]["status"], "failed")
        self.assertEqual(results["cases"]["baseline"]["profiling"]["status"], "not-requested")
        self.assertEqual(results["cases"]["second"]["profiling"]["status"], "not-requested")
        with (self.candidates / results["summary_csv"]).open(encoding="utf-8", newline="") as stream:
            summary = csv.DictReader(stream)
            self.assertEqual(tuple(summary.fieldnames), run_round.ROUND_SUMMARY_FIELDS)
            winner_row = next(row for row in summary if row["case"] == "winner")
        self.assertEqual((winner_row["git_commit"], winner_row["run_id"]), (sha(b"winner")[:40], sha(b"winner")[32:]))
        self.assertEqual(winner_row["triton"], "90")
        self.assertGreater(float(winner_row["speedup"]), 1.1)
        self.assertEqual(run_round.winner_candidates(self.candidates), ["winner", "tie", "second"])
        decisions = run_round.candidate_decisions(self.candidates)
        for name in ("unchecked", "unmatched"):
            self.assertEqual(decisions[name]["status"], "pending")
        for name in ("slight", "threshold", "regressed", "incorrect"):
            self.assertEqual(decisions[name]["status"], "rejected")

    def test_level_two_profiles_all_eligible_candidates(self):
        self.make_benchmark_round("qualifying", "threshold", "fastest", "unchecked-config", "incorrect")
        descriptor = self.candidates / run_round.ROUND
        plan = json.loads(descriptor.read_bytes())
        plan["config_checks"]["unchecked-config"]["hits"][0]["sha256"] = sha(b"other config")
        write_json(descriptor, plan)
        (self.baseline / "inputs").mkdir()
        (self.baseline / "inputs/record.pt").write_bytes(self.pt)
        calls = self.simulate(self.candidates, {
            "baseline": ([100], 3, "all", "passed"),
            "qualifying": ([96], 3, "all", "passed"),
            "threshold": ([97], 3, "all", "passed"),
            "fastest": ([90], 3, "all", "passed"),
            "unchecked-config": ([80], 3, "all", "passed"),
            "incorrect": ([40], 1, "all", "failed"),
        }, cli=True, profile_level=2, profile_failures=("qualifying",))
        self.assertEqual([call for call in calls if call.startswith("profile:")],
                         ["profile:qualifying", "profile:fastest"])
        dispatch = self.candidates / "candidates/fastest/output/dispatch_summary.csv"
        dispatch.write_text("invalid\n", encoding="utf-8")
        decisions = run_round.candidate_decisions(self.candidates)
        self.assertTrue(decisions["qualifying"]["eligible"])
        self.assertEqual(decisions["qualifying"]["profiling"]["status"], "failed")
        self.assertTrue(decisions["fastest"]["eligible"])
        self.assertEqual(decisions["fastest"]["profiling"]["status"], "invalid")
        self.assertFalse(decisions["unchecked-config"]["eligible"])

    def test_manual_candidates_are_registered_measured_and_archived(self):
        self.make_benchmark_round("generated")
        candidates = self.candidates / "candidates"
        parent_manifest = sha((self.baseline / "profile-manifest.json").read_bytes())
        prepared = {}
        for name, mode in (("manual-native", "native"), ("manual-tune", "tune"), ("manual-unverified", "native")):
            case = candidates / name
            self.create_case(case, pinned=True, parent_manifest=parent_manifest, comparison_run="same-round")
            manifest_path = case / "profile-manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            manifest["manual"] = {
                "name": name, "mode": mode, "source_commit": sha(b"generated")[:40],
                "commits": [{"sha": manifest["git_commit"], "message": "Manual optimization"}],
            }
            if mode == "native":
                manifest["required_files"][0]["sha256"] = write_json(
                    case / "configs" / CONFIG_NAME, {"config": {CONFIG_KEY: dict(CONFIG, BLOCK_N=32)}},
                )
            else:
                (case / "configs" / CONFIG_NAME).unlink()
                manifest["required_files"] = []
            write_json(manifest_path, manifest)
            prepared[name] = manifest
        rejected = candidates / "uncommitted"
        rejected.mkdir()
        (rejected / "ref.lock").touch()
        for case in (self.baseline, candidates / "generated", *(candidates / name for name in prepared)):
            (case / "inputs").mkdir()
            (case / "inputs/record.pt").write_bytes(self.pt)

        def prepare(root, case):
            self.assertEqual(root, self.candidates)
            if case == rejected:
                raise ValueError("Commit your changes")
            return prepared[case.name]

        native_path = f"configs/{CONFIG_NAME}"
        hit = {"kernel": "k", "key": CONFIG_KEY, "path": native_path, "options": dict(CONFIG, BLOCK_N=32),
               "sha256": prepared["manual-native"]["required_files"][0]["sha256"]}

        def config_witness(case, module, device):
            self.assertEqual((module, device), ("op", DEVICE))
            if case.name == "manual-unverified":
                raise ValueError("Missing native configuration witness")
            self.assertEqual(case.name, "manual-native")
            return [hit]

        with (patch.object(run_round, "_prepare_manual_candidate", side_effect=prepare) as manual_prepare,
              patch.object(run_round, "_manual_config_hits", side_effect=config_witness)):
            calls = self.simulate(self.candidates, {
                "baseline": ([100], 2, "all", "passed"), "generated": ([95], 2, "all", "passed"),
                "manual-native": ([80], 2, "all", "passed"), "manual-tune": ([85], 2, "all", "passed"),
                "manual-unverified": ([70], 2, "all", "passed"),
            }, cli=True)
        self.assertEqual(manual_prepare.call_count, 4)
        self.assertEqual(calls[:5], [
            "benchmark:baseline", "benchmark:generated", "benchmark:manual-native", "benchmark:manual-tune",
            "benchmark:manual-unverified",
        ])
        self.assertEqual([call for call in calls if call.startswith("profile:")], ["profile:manual-native"])
        plan, results, decisions = run_round.read_candidate_results(self.candidates)
        for name in prepared:
            self.assertEqual(plan["manual_candidates"][name], prepared[name]["manual"])
            self.assertEqual(plan["proposal_commits"][name], prepared[name]["git_commit"])
            self.assertEqual(results["cases"][name]["git_commit"], prepared[name]["git_commit"])
        self.assertEqual(run_round.rank_candidates(decisions), ["manual-native", "manual-tune", "generated"])
        self.assertEqual(decisions["manual-native"]["config_inventory"]["candidate"][native_path], hit["sha256"])
        self.assertEqual(decisions["manual-native"]["native_config_hits"]["candidate"], [hit])
        with (self.candidates / results["summary_csv"]).open(encoding="utf-8", newline="") as stream:
            rows = {row["case"]: row for row in csv.DictReader(stream)}
        self.assertEqual(rows["manual-unverified"]["triton"], "70")
        self.assertEqual(rows["manual-unverified"]["speedup"], "")
        with zipfile.ZipFile(self.candidates / f"{ROUND_ID}-return.zip") as archive:
            members = archive.namelist()
            for name in prepared:
                self.assertIn(f"{ROUND_ID}/candidates/{name}/profile-manifest.json", members)
            self.assertFalse(any("/uncommitted/" in member for member in members))

    def mark_integrated_round(self):
        descriptor = self.candidates / run_round.ROUND
        plan = json.loads(descriptor.read_bytes())
        control = "normalize-only-control"
        plan.update(integration={"control": control, "seed_build_sha256": sha(control.encode())},
                    profile_baseline=True)
        write_json(descriptor, plan)
        return control

    def test_integration_profiles_control_and_confirms_no_regression(self):
        self.make_benchmark_round("normalize-only-control", "narrow")
        control = self.mark_integrated_round()
        options = {
            "baseline": ([100, 200], 1, "filtered", "passed"),
            control: ([101, 200], 1, "filtered", "passed"),
            "narrow": ([95, 200], 2, "filtered", "passed"),
        }
        calls = self.simulate(self.candidates, options, profile_level=3)
        self.assertEqual([call for call in calls if call.startswith("profile:")],
                         ["profile:baseline", f"profile:{control}", "profile:narrow"])
        _, result, decisions = run_round.read_candidate_results(self.candidates)
        self.assertEqual(result["integration_validation"]["status"], "confirmed")
        self.assertEqual(decisions[control]["status"], "control")
        self.assertEqual(run_round.rank_candidates(decisions), ["narrow"])

    def test_slow_integration_keeps_the_independent_control(self):
        self.make_benchmark_round("normalize-only-control", "narrow")
        control = self.mark_integrated_round()
        options = {
            "baseline": ([100.1, 200], 1, "filtered", "passed"),
            control: ([100, 200], 1, "filtered", "passed"),
            "narrow": ([95, 200], 2, "filtered", "passed"),
        }
        calls = self.simulate(self.candidates, options)
        self.assertNotIn("profile:narrow", calls)
        _, result, decisions = run_round.read_candidate_results(self.candidates)
        self.assertEqual(result["integration_validation"]["status"], "rejected")
        self.assertTrue(result["integration_validation"]["control_usable"])
        self.assertEqual(run_round.rank_candidates(decisions), [])

    def test_incorrect_integration_keeps_the_independent_control(self):
        self.make_benchmark_round("normalize-only-control", "narrow")
        control = self.mark_integrated_round()
        options = {
            "baseline": ([90, 200], 1, "filtered", "failed"),
            control: ([100, 200], 1, "filtered", "passed"),
            "narrow": ([95, 200], 2, "filtered", "passed"),
        }
        self.simulate(self.candidates, options, profile_level=3)
        result = run_round.load_round_results(self.candidates)
        self.assertEqual(result["integration_validation"]["status"], "rejected")
        self.assertTrue(result["integration_validation"]["control_usable"])

    def test_grouped_variant_profile_binds_same_named_dispatches_to_distinct_ir(self):
        root = self.root
        (root / "output").mkdir()
        (root / "decode_attention.py").write_text(
            "    if tl.load(V_Scatter_Flags + cur_batch) == 0:\n"
            "        tl.store(V_Scatter_Flags + cur_batch, 0)\n", encoding="utf-8")
        stem = run_round.GROUPED_STAGE1
        bodies = {
            f"output/{stem}.ttgir": '#loc = loc("/code/decode_attention.py":2:8)\n',
            f"output/{stem}.amdgcn": "buffer_load_dwordx4 v[0:3], v0, s[0:3], 0 offen\n",
            f"output/ABCD-1-{stem}.ttgir": '#loc = loc("/code/decode_attention.py":1:7)\n',
            f"output/ABCD-1-{stem}.amdgcn": " buffer_load_ubyte v0, v0, s[0:3], 0 offen\n ds_write_b8 v1, v0\n",
            f"output/{stem}_metrics_xcd_0_trace1_result1_dispatch25.csv": "LDS size,Bytes,256\n",
            f"output/{stem}_metrics_xcd_0_trace1_result1_dispatch26.csv": "LDS size,Bytes,8192\n",
            "output/dispatch_summary.csv": f"Dispatch id,Kernel,Duration [ms]\n26,{stem},0.02\n25,{stem},0.19\n",
        }
        for path, value in bodies.items():
            (root / path).write_text(value, encoding="utf-8")
        profile = run_round._grouped_v_dispatches(root, dict.fromkeys(bodies))
        self.assertEqual(profile["status"], "observed")
        wide, residual = profile["traces"]["output/dispatch_summary.csv"]
        self.assertEqual((wide["role"], wide["dispatch_id"], wide["ds_write_b8"]), ("wide", 25, 0))
        self.assertEqual((residual["role"], residual["dispatch_id"], residual["buffer_load_ubyte"]),
                         ("residual", 26, 1))
        (xcd,) = residual["metrics"].values()
        self.assertEqual(xcd["LDS size"]["value"], "8192")

    def test_level_three_profiles_correct_candidates_without_a_successful_baseline(self):
        names = ("slow", "fast", "unchecked", "incorrect", "error")
        self.make_benchmark_round(*names)
        for root in (self.baseline, *(self.candidates / "candidates" / name for name in names)):
            (root / "inputs").mkdir()
            (root / "inputs/record.pt").write_bytes(self.pt)
        stale_cache = self.baseline / ".triton-cache.abandoned"
        stale_cache.mkdir()
        (stale_cache / "scratch").touch()
        options = {
            "baseline": (None, 0, "all", None),
            "slow": ([115], 2, "all", "passed"),
            "fast": ([99], 2, "all", "passed"),
            "unchecked": ([50], 2, "all", None),
            "incorrect": ([40], 2, "all", "failed"),
            "error": (None, 0, "all", None),
        }
        calls = self.simulate(self.candidates, options, cli=True, profile_level=3, profile_option="--profile-level")
        self.assertEqual(calls, [*[f"benchmark:{name}" for name in options],
                                 "profile:slow", "profile:fast", "discard:unchecked", "discard:incorrect"])
        results = run_round.load_round_results(self.candidates)
        self.assertEqual(results["cases"]["baseline"]["status"], "failed")
        self.assertEqual(results["cases"]["slow"]["profiling"]["status"], "success")
        with (self.candidates / results["summary_csv"]).open(encoding="utf-8", newline="") as stream:
            slow_row = next(row for row in csv.DictReader(stream) if row["case"] == "slow")
        self.assertEqual((slow_row["triton"], slow_row["speedup"]), ("115", ""))
        self.assertEqual(run_round.winner_candidates(self.candidates), [])
        archive = self.candidates / f"{ROUND_ID}-return.zip"
        with zipfile.ZipFile(archive) as contents:
            self.assertIn(f"{ROUND_ID}/round-results.json", contents.namelist())
            self.assertNotIn(f"{ROUND_ID}/{archive.name}", contents.namelist())
            self.assertFalse(any(".triton-cache." in name for name in contents.namelist()))

    def test_comparative_levels_skip_profiling_without_a_correct_baseline(self):
        original_root = self.root
        for level in (1, 2):
            with self.subTest(level=level):
                self.root = original_root / f"level-{level}"
                self.make_benchmark_round("fast")
                calls = self.simulate(self.candidates, {
                    "baseline": ([100], 2, "all", "failed"),
                    "fast": ([90], 2, "all", "passed"),
                }, profile_level=level)
                self.assertEqual(calls, ["benchmark:baseline", "benchmark:fast", "discard:baseline", "discard:fast"])
                self.assertEqual(run_round.winner_candidates(self.candidates), [])

    def test_invalid_profile_cli_options_exit_with_usage_error(self):
        for flags in (["-p", "4"], ["--all-profiling"]):
            with (self.subTest(flags=flags), patch.object(sys, "argv", ["run_round.py", *flags]),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised):
                run_round.main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
