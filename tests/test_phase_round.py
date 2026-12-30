import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
sys.path.insert(0, str(SCRIPTS))
from build_round import OPTIMIZATION_LOG, build_next_round, inspect_round, workspace
from optimization_log import append
import run_round


CONFIG_NAME = "work-device=gfx938_cu72.json"
ORDINARY_CONFIG = "config/inference-device=gfx938_cu72.json"
OLD_FALLBACK = "configs/old/old-device=gfx938_cu72.json"
NEW_FALLBACK = "configs/new/new-device=gfx938_cu72.json"


class PhaseRoundTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        files = {
            "inputs/example-01234567abcd.pt": b"recorded input",
            "example.py": b"def compute():\n    return 1\n",
            "tune_example.py": b"from example import compute\n",
            "prof.py": b"from tune_example import compute as target\n",
            "prof.sh": b"#!/usr/bin/env bash\nexport TEST_LAYOUT=page\n",
            "collect_profile_artifacts.py": b"# case collector\n",
            ORDINARY_CONFIG: b'{"config": {"(1,)": {"num_warps": 2}}}',
        }
        for name, data in files.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        workspace.seal(self.source, operator="example", entry="compute", pt="inputs/example-01234567abcd.pt",
                       code=["example.py", "tune_example.py"],
                       runtime=["prof.py", "prof.sh", "collect_profile_artifacts.py", ORDINARY_CONFIG])
        self.finish_case(self.source)
        self.spec = self.root / "spec.json"
        self.out = self.root / "deliveries"
        checks = patch("check_config_hits.check_config_hits", side_effect=self.config_hits)
        self.addCleanup(checks.stop)
        self.config_check = checks.start()

    @staticmethod
    def config_hits(case, *, module, device, environment):
        if case.name == "missing":
            raise ValueError("work on gfx938_cu72 has no key (2,) in configs/" + CONFIG_NAME)
        relative = f"configs/{CONFIG_NAME}"
        return [{"kernel": "work", "key": "(1,)", "path": relative, "device": "gfx938_cu72",
                 "sha256": workspace._file_sha256(case / relative)}]

    @staticmethod
    def finish_case(case, comparison_run=None):
        output = case / "output"
        tuned = "from tune_example import" in (case / "prof.py").read_text(encoding="utf-8")
        output.mkdir()
        if tuned:
            configs = output / "configs"
            configs.mkdir()
            tuned_code = (case / "tune_example.py").read_text(encoding="utf-8")
            options = {"num_warps": 2 if "num_warps=2" in tuned_code else 4}
            (configs / CONFIG_NAME).write_text(json.dumps({"config": {"(1,)": options}}))
            fallback = output / (NEW_FALLBACK if "num_warps=2" in tuned_code else OLD_FALLBACK)
            fallback.parent.mkdir()
            fallback.write_bytes((configs / CONFIG_NAME).read_bytes())
        token = workspace.begin(case)
        observed = {"device": {"arch": "gfx938", "compute_units": 72}, "runtime": {"triton": "test"},
                    "extra": {"tuning_mode": "tuned" if tuned else "native"}}
        run = workspace.finish(case, token, observed, comparison_run=comparison_run)
        (output / "correctness.log").write_text("Reference passed\n")
        workspace._write(output / "correctness.json", workspace._json_bytes({
            "status": "passed", "evidence": "output/correctness.log",
            **{key: run[key] for key in ("run_id", "build_sha256", "pt_sha256")},
        }))

    def write_spec(self, source, values, *, tune=False):
        plans = []
        code = source / "example.py"
        original = code.read_bytes()
        for name, value in values:
            code.write_text(f"def compute():\n    return {value}\n", encoding="utf-8", newline="\n")
            diff = workspace._git(source, "diff", "--binary", "--", "example.py").stdout
            (self.root / f"{name}.patch").write_bytes(diff)
            plans.append({"name": name, "proposal_id": name, "text": name, "patch": f"{name}.patch"})
        code.write_bytes(original)
        if tune:
            code = source / "tune_example.py"
            original = code.read_bytes()
            code.write_bytes(original + b"configs = [triton.Config({}, num_warps=2)]\n")
            diff = workspace._git(source, "diff", "--binary", "--", code.name).stdout
            code.write_bytes(original)
            (self.root / "tune.patch").write_bytes(diff)
            plans.append({"name": "retune", "proposal_id": "retune", "text": "Test two warps",
                          "patch": "tune.patch", "mode": "tune"})
        self.spec.write_text(json.dumps({"candidates": plans}), encoding="utf-8")

    def returned(self, build, times):
        root = Path(build["directory"])
        profiled = []

        def replay(case, *, comparison_run=None, benchmark_files=None, benchmark_stage=False):
            self.assertTrue(benchmark_stage)
            value = times[case.name]
            if value is None:
                raise ValueError("device case failed")
            for name in ("output", "perf_out"):
                old = case / name
                if old.is_dir():
                    old.rename(self.root / f"{case.name}-{name}-previous")
            self.finish_case(case, comparison_run)
            path = case / "perf_out" / case.name / "recorded.csv"
            path.parent.mkdir(parents=True)
            path.write_text(f"triton,unit\n{value},us\n")
            benchmark_files.append(path)
            return run_round._read_measurements([path], case)

        def sample(case, run, option):
            if option == "--profile-only":
                profiled.append(case.name)
                workspace._write(case / "output" / "dispatch-coverage.json", workspace._json_bytes({
                    "schema_version": 1, "mode": "filtered", "run_id": run["run_id"],
                    "tuning_mode": run["environment"]["extra"]["tuning_mode"],
                }))

        with (patch.object(run_round, "_profile", side_effect=replay),
              patch.object(run_round, "_benchmark_cache_action", side_effect=sample),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            run_round.run_round(root)
        return run_round.write_round_zip(root, root / f"{root.name}-return.zip"), profiled

    def test_first_round_rejects_an_existing_journal_for_another_operator(self):
        self.write_spec(self.source, [("faster", 2)])
        journal = self.out / OPTIMIZATION_LOG
        append(journal, {"type": "analysis", "operator": "project.operator.compute",
                         "build_sha256": "a" * 64, "text": "Existing operator evidence"})
        before = {path.name: path.read_bytes() for path in self.out.iterdir()}

        with self.assertRaisesRegex(ValueError, r"belongs to 'project\.operator\.compute'.*'example'"):
            build_next_round(self.source, self.spec, self.out, stamp="20261209110000")

        self.config_check.assert_not_called()
        self.assertEqual({path.name: path.read_bytes() for path in self.out.iterdir()}, before)

    def test_selects_fastest_and_replays_other_winners_in_new_round(self):
        self.write_spec(self.source, [
            ("just-over", 5), ("faster", 2), ("exact", 6), ("slight", 7), ("failed", 3), ("missing", 4),
        ], tune=True)
        build = build_next_round(self.source, self.spec, self.out, stamp="20261209110000")
        self.assertEqual(Path(build["archive"]).name, "01234567abcd-20261209110000.zip")
        self.assertIn("has no key (2,)", build["skipped"]["missing"])
        with ZipFile(build["archive"]) as delivery:
            members = delivery.namelist()
            self.assertEqual(sum(name.endswith("/prof.py") for name in members), 7)
            self.assertFalse(any("full_opts" in name or "check_config_hits.py" in name for name in members))
            root = Path(build["directory"]).name
            self.assertFalse(any("/config/" in name for name in members))
            captured = (self.source / "output/configs" / CONFIG_NAME).read_bytes()
            for case in ("baseline", "candidates/just-over", "candidates/faster", "candidates/exact",
                         "candidates/slight", "candidates/failed", "candidates/retune"):
                self.assertEqual(delivery.read(f"{root}/{case}/configs/{CONFIG_NAME}"), captured)
            self.assertIn(b"from example import", delivery.read(f"{root}/candidates/faster/prof.py"))
            self.assertIn(b"from tune_example import", delivery.read(f"{root}/candidates/retune/prof.py"))
        returned, profiled = self.returned(build, {
            "baseline": 100, "just-over": 96.99, "faster": 95, "exact": 97, "slight": 99,
            "failed": None, "retune": 92,
        })
        self.assertEqual(returned.name, "01234567abcd-20261209110000-return.zip")
        self.assertEqual(profiled, ["retune"])
        inspection = inspect_round(returned)
        self.assertEqual(inspection["baseline"], f"candidates/{profiled[0]}")
        self.assertEqual(inspection["carryover"], ["faster", "just-over"])
        self.assertFalse(inspection["decisions"]["exact"]["eligible"])
        self.assertFalse(inspection["decisions"]["slight"]["eligible"])
        first_round = Path(build["directory"])
        previous = json.loads((first_round / "round.json").read_bytes())
        old = first_round / "candidates/retune"
        winner_run = json.loads((old / "output/profile-run.json").read_bytes())
        winner_commit = workspace._git(old, "rev-parse", "HEAD").stdout.decode().strip()
        self.write_spec(old, [("next", 4)])
        following = build_next_round(returned, self.spec, self.out, stamp="20261209120000")
        self.assertEqual(Path(following["archive"]).name, "01234567abcd-20261209120000.zip")
        self.assertEqual(list(following["candidates"]), ["faster", "just-over", "next"])
        new = Path(following["directory"])
        descriptor = json.loads((new / "round.json").read_bytes())
        self.assertEqual(descriptor["candidates"], ["faster", "just-over", "next"])
        self.assertEqual(descriptor["source_run_id"], winner_run["run_id"])
        self.assertEqual(descriptor["carried_from"], {
            name: previous["proposal_commits"][name] for name in ("faster", "just-over")
        })
        self.assertEqual((new / "baseline/example.py").read_bytes(), (old / "example.py").read_bytes())
        self.assertEqual((new / "baseline/tune_example.py").read_bytes(), (old / "tune_example.py").read_bytes())
        self.assertEqual((new / "baseline/configs" / CONFIG_NAME).read_bytes(),
                         (old / "output/configs" / CONFIG_NAME).read_bytes())
        self.assertTrue((old / OLD_FALLBACK).is_file())
        expected = {f"configs/{CONFIG_NAME}", NEW_FALLBACK}
        with ZipFile(following["archive"]) as delivery:
            for case in ("baseline", "candidates/faster", "candidates/just-over", "candidates/next"):
                folder = new / case
                self.assertFalse((folder / "config").exists())
                self.assertFalse((folder / "configs/old").exists())
                manifest = workspace.load_verified(folder)
                self.assertEqual(manifest["fixed_config_dir"], "configs")
                self.assertEqual({p for p in workspace._source_paths(manifest) if p.startswith("configs/")}, expected)
                self.assertEqual(workspace._git_paths(folder, "ls-tree", "-r", "--name-only", "-z", "HEAD",
                                                      "--", "config", "configs"), expected)
                prefix = f"{new.name}/{case}/"
                self.assertEqual({p.removeprefix(prefix) for p in delivery.namelist()
                                  if p.startswith((prefix + "config/", prefix + "configs/"))
                                  and not p.endswith("/")}, expected)
                for key in expected:
                    self.assertEqual(delivery.read(prefix + key), (old / "output" / key).read_bytes())
        self.assertIn("from example import", (new / "baseline/prof.py").read_text())
        self.assertIn("return 2", (new / "candidates/faster/example.py").read_text())
        self.assertIn("return 5", (new / "candidates/just-over/example.py").read_text())
        self.assertIn("return 4", (new / "candidates/next/example.py").read_text())
        promotion = following["promotion"]
        self.assertEqual(promotion["git_commit"], winner_commit)
        self.assertEqual(promotion["decision"]["git_commit"], winner_commit)
        self.assertEqual(promotion["decision"]["run_id"], winner_run["run_id"])
        log = (self.out / "优化日志.md").read_text(encoding="utf-8")
        self.assertIn(promotion["git_commit"], log)
        self.assertIn(promotion["decision"]["run_id"], log)
        self.assertIn("100 us → 92 us", log)
        self.assertIn(promotion["summary_csv"], log)

    def test_manual_winner_and_replay_keep_committed_source_and_config(self):
        self.write_spec(self.source, [("automatic", 2)])
        build = build_next_round(self.source, self.spec, self.out, stamp="20261209110000")
        root = Path(build["directory"])
        baseline = root / "baseline"
        automatic = root / "candidates/automatic"
        winning = root / "candidates/manual-best"
        replayed = root / "candidates/manual-other"
        shutil.copytree(automatic, winning)
        shutil.copytree(baseline, replayed)

        origin = workspace._head(automatic)
        config = f"configs/{CONFIG_NAME}"
        options = {"config": {"(1,)": {"num_warps": 8}}}
        (winning / config).write_text(json.dumps(options), encoding="utf-8")
        first = workspace._commit_sources(winning, [config], "Test eight warps\n\nKeep shape and input fixed.")
        (winning / "trial.py").write_bytes(b"trial = 1\n")
        trial = workspace._commit_sources(winning, ["trial.py"], "Try an extra dependency")
        workspace._git(winning, "-c", "user.name=Kernel Profiling", "-c", "user.email=profiling@localhost",
                       "revert", "--no-edit", trial)
        head = workspace._head(winning)

        extra = "configs/extra-device=gfx938_cu72.json"
        (replayed / extra).write_text(json.dumps(options), encoding="utf-8")
        (replayed / "helper.py").write_bytes(b"READ_WIDTH = 4\n")
        carried_head = workspace._commit_sources(replayed, [extra, "helper.py"], "Record alternative launch config")

        with patch.object(run_round, "_manual_config_hits",
                          side_effect=lambda case, module, device: self.config_hits(
                              case, module=module, device=device, environment=[])):
            returned, profiled = self.returned(build, {"baseline": 100, "automatic": 99,
                                                        "manual-best": 82, "manual-other": 90})
        self.assertEqual(profiled, ["manual-best"])
        provenance = inspect_round(returned)["manual_winner"]
        self.assertEqual((provenance["source_commit"], provenance["git_commit"]), (origin, head))
        self.assertEqual([item["sha"] for item in provenance["commits"]], [first, trial, head])
        self.assertEqual(provenance["files_manual"], [config])
        self.assertEqual(provenance["files_inherited"], ["example.py"])
        self.assertNotIn(b"trial.py", (winning / "changes.patch").read_bytes())

        summary = "Use eight warps for this recorded workload and keep the inherited implementation."
        self.spec.write_text(json.dumps({"candidates": [], "manual_promotion_summary": {
            "git_commit": head, "text": summary,
        }}), encoding="utf-8")
        following = build_next_round(returned, self.spec, self.out, stamp="20261209120000")
        new = Path(following["directory"])
        self.assertEqual(following["promotion"]["git_commit"], head)
        self.assertEqual(json.loads((new / "baseline" / config).read_bytes()), options)
        self.assertEqual((new / "baseline" / OLD_FALLBACK).read_bytes(), (winning / OLD_FALLBACK).read_bytes())
        self.assertIn(b"return 2", (new / "baseline/example.py").read_bytes())
        replay = new / "candidates/manual-other"
        self.assertEqual((replay / "helper.py").read_bytes(), b"READ_WIDTH = 4\n")
        self.assertEqual(json.loads((replay / extra).read_bytes()), options)
        self.assertEqual(json.loads((replay / config).read_bytes()), options)
        plan = json.loads((new / "round.json").read_bytes())
        self.assertEqual(plan["manual_replays"], {"manual-other": carried_head})
        replay_manifest = workspace.load_verified(replay)
        self.assertEqual(replay_manifest["manual_replay"], carried_head)
        self.assertEqual(replay_manifest["manual_origin"]["commits"][0]["message"], "Record alternative launch config")
        log = self.out / "优化日志.md"
        self.assertIn(summary, log.read_text(encoding="utf-8"))
        self.assertIn("Keep shape and input fixed.", log.with_suffix(".events.json").read_text(encoding="utf-8"))

        replay_return, profiled = self.returned(following, {"baseline": 82, "manual-other": 75})
        self.assertEqual(profiled, ["manual-other"])
        replay_winner = inspect_round(replay_return)["manual_winner"]
        self.assertEqual(replay_winner["git_commit"], replay_manifest["git_commit"])
        self.assertEqual(replay_winner["manual_origin"]["original_git_commit"], carried_head)

    def test_native_round_filters_warmed_kernel_symbols(self):
        bash = shutil.which("bash")
        if os.name == "nt":
            git = shutil.which("git")
            bash = Path(git).parent.parent / "bin/bash.exe" if git else None
        if not bash or not Path(bash).is_file():
            self.skipTest("Bash is not available")

        self.write_spec(self.source, [("full-page-v", 2), ("fused-single-split", 3)])
        build = build_next_round(self.source, self.spec, self.out, stamp="20261209110000")
        delivery = Path(build["directory"])
        stage1 = "_fwd_grouped_kernel_stage1"
        stage2 = "_fwd_kernel_stage2"
        tools = self.root / "tools"
        tools.mkdir()
        warmup = tools / "warmup.py"
        warmup.write_text(
            "from pathlib import Path\n"
            "import os\n"
            "import runpy\n"
            "cache = Path(os.environ['TRITON_CACHE_DIR']) / 'hash'\n"
            "cache.mkdir()\n"
            f"kernels = ({stage1!r},) if runpy.run_path('example.py')['compute']() == 3 else ({stage1!r}, {stage2!r})\n"
            "(cache / 'frontend_only.ttgir').touch()\n"
            "if not os.environ.get('NO_CODE_OBJECTS'):\n"
            "    for kernel in kernels:\n"
            "        (cache / f'{kernel}.amdgcn').touch()\n",
            encoding="utf-8",
        )
        python = shlex.quote(Path(sys.executable).as_posix())
        mocks = {
            "python": ('if [[ "$1" == prof.py ]]; then\n'
                       f'    exec {python} {shlex.quote(warmup.as_posix())}\n'
                       f'fi\nexec {python} "$@"\n'),
            "xprof": 'printf "%s\\n" "$@" > output/xprof-arguments.txt\nexit 42\n',
            "xcu": 'exit 1\n',
        }
        for name, script in mocks.items():
            tool = tools / name
            tool.write_bytes(("#!/usr/bin/env bash\nset -e\n" + script).encode("utf-8"))
            tool.chmod(0o755)
        cmd = [str(bash), "-c", 'export PATH="$(cd -- "$1" && pwd -P):/usr/bin:/bin"; bash prof.sh',
               "bash", tools.as_posix()]

        for case, kernels in (("baseline", [stage1, stage2]), ("candidates/full-page-v", [stage1, stage2]),
                              ("candidates/fused-single-split", [stage1])):
            with self.subTest(case=case):
                result = subprocess.run(cmd, cwd=delivery / case, capture_output=True, text=True)
                self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
                args = (delivery / case / "output/xprof-arguments.txt").read_text().splitlines()
                self.assertIn("--kernels", args)
                self.assertEqual(args[args.index("--kernels") + 1], ",".join(kernels))

        baseline = delivery / "baseline"
        failed = subprocess.run(cmd, cwd=baseline, capture_output=True, text=True,
                                env={**os.environ, "NO_CODE_OBJECTS": "1"})
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse((baseline / "output/xprof-arguments.txt").exists())

    def test_reuses_old_baseline_when_no_candidate_exceeds_threshold(self):
        # An older profiling return recorded the singular export path in its run metadata.
        output = self.source / "output"
        (output / "configs").rename(output / "config")
        run = json.loads((output / "profile-run.json").read_bytes())
        for item in run["effective_configs"]:
            item["path"] = item["path"].replace("output/configs/", "output/config/")
        workspace._write(output / "profile-run.json", workspace._json_bytes(run), replace=True)
        self.write_spec(self.source, [("first", 2), ("second", 3)])
        build = build_next_round(self.source, self.spec, self.out, stamp="20261209130000")
        self.assertEqual((Path(build["directory"]) / "baseline/configs" / CONFIG_NAME).read_bytes(),
                         (output / "config" / CONFIG_NAME).read_bytes())
        returned, profiled = self.returned(build, {"baseline": 100, "first": 97, "second": None})
        self.assertEqual(profiled, [])
        self.assertEqual(inspect_round(returned)["baseline"], "baseline")
        following = build_next_round(returned, self.spec, self.out, stamp="20261209140000")
        self.assertIsNone(following["promotion"])
        self.assertEqual((Path(following["directory"]) / "baseline" / OLD_FALLBACK).read_bytes(),
                         (Path(build["directory"]) / "baseline" / OLD_FALLBACK).read_bytes())
        self.assertFalse((self.out / "优化日志.md").exists())

    def test_conflicting_carried_patch_stays_out_of_baseline(self):
        self.write_spec(self.source, [("first", 2), ("second", 3)])
        build = build_next_round(self.source, self.spec, self.out, stamp="20261209150000")
        returned, _ = self.returned(build, {"baseline": 100, "first": 96, "second": 94})
        chosen = Path(build["directory"]) / "candidates/second"
        self.write_spec(chosen, [("third", 4)])
        with self.assertRaisesRegex(ValueError, "Cannot integrate eligible candidate first"):
            build_next_round(returned, self.spec, self.out, stamp="20261209160000", merge_eligible=True)
        self.assertFalse((self.out / "01234567abcd-20261209160000").exists())
        self.assertFalse((self.out / "01234567abcd-20261209160000.zip").exists())
        following = build_next_round(returned, self.spec, self.out, stamp="20261209160000")
        root = Path(following["directory"])
        self.assertIn("first", following["skipped"])
        self.assertIn("return 3", (root / "baseline/example.py").read_text())
        self.assertIn("return 4", (root / "candidates/third/example.py").read_text())

    def test_merge_eligible_keeps_measured_winner_and_builds_exact_reverse_control(self):
        self.write_spec(self.source, [("normalize", 2)])
        tune = self.source / "tune_example.py"
        original = tune.read_bytes()
        tune.write_bytes(original + b"PACKED = True\n")
        delta = workspace._git(self.source, "diff", "--binary", "--", tune.name).stdout
        tune.write_bytes(original)
        (self.root / "packed.patch").write_bytes(delta)
        spec = json.loads(self.spec.read_bytes())
        spec["candidates"].append({"name": "packed", "proposal_id": "packed", "text": "packed", "patch": "packed.patch"})
        self.spec.write_text(json.dumps(spec), encoding="utf-8")
        original_round = build_next_round(self.source, self.spec, self.out, stamp="20261209170000")
        returned, _ = self.returned(original_round, {"baseline": 100, "normalize": 90, "packed": 94})
        original_root = Path(original_round["directory"])
        measured = original_root / "candidates/normalize"
        expected = original_round["candidates"]["normalize"]["manifest"]
        packed_commit = original_round["candidates"]["packed"]["commits"][0]

        self.write_spec(measured, [("wide-v-specialized", 9)])
        spec = json.loads(self.spec.read_bytes())
        spec["profile_variants"] = {"wide-v-specialized": "grouped-wide-v"}
        self.spec.write_text(json.dumps(spec), encoding="utf-8")
        following = build_next_round(returned, self.spec, self.out, stamp="20261209180000", merge_eligible=True)
        root = Path(following["directory"])
        descriptor = json.loads((root / "round.json").read_bytes())
        self.assertTrue(descriptor["profile_baseline"])
        self.assertEqual(descriptor["profile_variants"], spec["profile_variants"])
        self.assertEqual(descriptor["candidates"], ["normalize-only-control", "wide-v-specialized"])
        self.assertEqual(descriptor["carried_from"], {})
        integration = descriptor["integration"]
        self.assertEqual(integration["control"], "normalize-only-control")
        self.assertEqual(integration["seed_build_sha256"], expected["build_sha256"])
        self.assertEqual([(item["candidate"], item["original_commit"]) for item in integration["commits"]],
                         [("normalize", expected["git_commit"]), ("packed", packed_commit)])
        merged, control = root / "baseline", root / "candidates/normalize-only-control"
        merged_head = workspace._head(merged)
        self.assertEqual([item["git_commit"] for item in integration["commits"]], [expected["git_commit"], merged_head])
        self.assertEqual(workspace._git(merged, "rev-parse", "HEAD^").stdout.decode().strip(), expected["git_commit"])
        self.assertEqual(workspace._git(control, "rev-parse", "HEAD^{tree}").stdout,
                         workspace._git(measured, "rev-parse", "HEAD^{tree}").stdout)
        self.assertEqual(workspace.load_verified(control)["build_sha256"], expected["build_sha256"])
        self.assertEqual((merged / "example.py").read_bytes(), (measured / "example.py").read_bytes())
        self.assertIn(b"PACKED = True", (merged / tune.name).read_bytes())
        self.assertIn("normalize-only-control", descriptor["config_checks"])

    def test_source_config_must_match_profile_run(self):
        self.write_spec(self.source, [("first", 2)])
        config, = (self.source / "output/configs").glob("*.json")
        config.write_bytes(config.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "verified autotune winners"):
            build_next_round(self.source, self.spec, self.out)
