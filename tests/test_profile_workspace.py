import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "standalone-triton-op" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import profile_workspace as workspace


class ProfileWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "original"
        self.base.mkdir()
        self.files = {
            "kernels/stage one.py": b"LANES = 16",
            "wrapper.py": b"GRID = (2, 8)\n",
            "inputs/case.pt": b"\x00\xfe\x03",
            "prof.sh": b"#!/bin/bash\npython prof.py\n",
            "prof.py": b"from wrapper import GRID\n",
            "configs/fixed.json": b'{"num_warps":4}\n',
        }
        for name, data in self.files.items():
            file = self.base / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        self.options = {"operator": "test-op", "entry": "run", "pt": "inputs/case.pt",
                        "code": ["wrapper.py", "kernels/stage one.py"],
                        "runtime": ["prof.sh", "prof.py", "configs/fixed.json"]}
        self.candidate = self.root / "candidate"
        self.archive = self.root / "candidate.zip"

    def clone(self):
        base_manifest = workspace.seal(self.base, **self.options)
        workspace.clone(self.base, self.candidate, proposal="baseline/S01", comparison_run="original-run")
        return base_manifest

    def test_normalize_config_loader_only_changes_native_directory_literal(self):
        source = (
            b"\xef\xbb\xbf_CONFIG_DIR = Path(__file__).resolve().parent / 'config'  # config\r\n"
            b'OTHER = Path(__file__).resolve().parent / "config"\r\n'
            b'key = data["config"]\r\n'
            b'example = """_CONFIG_DIR = Path(__file__).resolve().parent / "config" """\r\n'
        )
        updated = workspace.normalize_config_loader(source)
        self.assertEqual(updated, source.replace(b"'config'", b"'configs'"))
        self.assertEqual(workspace.normalize_config_loader(updated), updated)
        self.assertEqual(workspace.normalize_config_path("config/sub/config.json"), "configs/sub/config.json")
        self.assertEqual(workspace.normalize_config_path("config/module.py"), "config/module.py")

    def test_config_inventory_distinguishes_fixed_and_ordinary_exports(self):
        def inventory(*roots):
            return {"required_files": [{"path": f"{name}/config.json"} for name in roots]}

        for root in ("config", "configs"):
            self.assertIsNone(workspace.fixed_config_directory(inventory(root)))
            self.assertEqual(workspace.fixed_config_directory(dict(inventory(root), fixed_config_dir=root)), root)
        self.assertEqual(workspace.fixed_config_directory(inventory("frozen_configs")), "frozen_configs")
        with self.assertRaisesRegex(ValueError, "Conflicting configuration directories"):
            workspace.fixed_config_directory(inventory("config", "configs"))
        with self.assertRaisesRegex(ValueError, "Invalid copied configuration directory"):
            workspace.fixed_config_directory(dict(inventory("configs"), fixed_config_dir="config"))
        (self.base / "config").mkdir()
        (self.base / "config/README").write_bytes(b"Unrelated to tuning")
        workspace._check_config_roots(self.base)
        (self.base / "config/obsolete.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Conflicting configuration directories"):
            workspace._check_config_roots(self.base)

    def test_migration_keeps_old_seal_and_records_new_commit(self):
        (self.base / "configs").rename(self.base / "config")
        source = b'_CONFIG_DIR = Path(__file__).resolve().parent / "config"\n'
        (self.base / "wrapper.py").write_bytes(source)
        (self.base / "profile_workspace.py").write_bytes(b"# old helper\n")
        self.options["runtime"] = ["prof.sh", "prof.py", "config/fixed.json", "profile_workspace.py"]
        old = workspace.seal(self.base, **self.options, fixed_config_dir="config")
        copied = workspace.copy_baseline(self.base, self.candidate, standalone=True)
        migrated = workspace.migrate_config_layout(self.candidate, copied)
        self.assertEqual(workspace.load_verified(self.base), old)
        self.assertEqual(workspace.load_verified(self.candidate), migrated)
        self.assertEqual((self.base / "wrapper.py").read_bytes(), source)
        self.assertIn(b'/ "configs"', (self.candidate / "wrapper.py").read_bytes())
        self.assertNotEqual(old["code_sha256"], migrated["code_sha256"])
        self.assertEqual(migrated["fixed_config_dir"], "configs")
        self.assertFalse((self.candidate / "config").exists())
        self.assertEqual((self.candidate / "configs/fixed.json").read_bytes(), self.files["configs/fixed.json"])
        self.assertEqual((self.candidate / "profile_workspace.py").read_bytes(), Path(workspace.__file__).read_bytes())
        self.assertEqual(workspace._git(self.candidate, "rev-parse", "HEAD^").stdout.decode().strip(),
                         workspace._head(self.base))
        self.assertEqual(workspace.migrate_config_layout(self.candidate, migrated), migrated)

    def test_build_digest_uses_code_and_pt_bytes(self):
        manifest = workspace.seal(self.base, **self.options)
        expected_hashes = [[name, hashlib.sha256(self.files[name]).hexdigest()]
                           for name in sorted(self.options["code"])]
        canonical = json.dumps(expected_hashes, ensure_ascii=False, separators=(",", ":")).encode()
        code_digest = hashlib.sha256(canonical).digest()
        pt_digest = hashlib.sha256(self.files["inputs/case.pt"]).digest()
        expected = hashlib.sha256(code_digest + pt_digest).hexdigest()
        self.assertEqual(manifest["build_sha256"], expected)
        self.assertEqual(manifest["build_id"], expected[:12])

    def test_clone_and_package_keep_only_runtime_files_and_git_history(self):
        (self.base / "output").mkdir()
        (self.base / "output" / "prior.perf").write_bytes(b"ignored")
        (self.base / "output_20261128.tar.gz").write_bytes(b"ignored")
        base_manifest = self.clone()
        self.assertFalse((self.candidate / "output").exists())
        for result_dir in ("perf_out", "perf_out_20261207120902"):
            (self.candidate / result_dir).mkdir()
            csv_path = f"{result_dir}/benchmark.csv"
            (self.candidate / csv_path).write_bytes(b"case,ms\nfixture,0.01\n")
            ignored = subprocess.run(["git", "check-ignore", "--", csv_path], cwd=self.candidate,
                                     check=True, capture_output=True)
            self.assertEqual(ignored.stdout.decode().strip(), csv_path)
        (self.candidate / "kernels/stage one.py").write_bytes(b"LANES = 32")
        result = workspace.package(self.base, self.candidate, self.archive)
        self.assertNotEqual(result["build_id"], base_manifest["build_id"])
        self.assertEqual(result["pt_sha256"], base_manifest["pt_sha256"])
        self.assertEqual(result["proposal_id"], "baseline/S01")
        self.assertEqual(workspace.load_verified(self.candidate), result)
        self.assertEqual(workspace.load_verified(self.base), base_manifest)
        with zipfile.ZipFile(self.archive) as archive:
            self.assertIsNone(archive.testzip())
            git_files = {name for name in archive.namelist() if name.startswith(".git/")}
            self.assertIn(".git/HEAD", git_files)
            self.assertFalse(any(name.startswith(".git/hooks/") for name in git_files))
            self.assertEqual(set(archive.namelist()) - git_files,
                             {*self.files, workspace.MANIFEST, workspace.PATCH})
            self.assertEqual(archive.read("inputs/case.pt"), self.files["inputs/case.pt"])
            self.assertEqual(archive.read(workspace.PATCH), (self.candidate / workspace.PATCH).read_bytes())
            extracted = self.root / "unzipped"
            archive.extractall(extracted)
        self.assertEqual(workspace.load_verified(extracted), result)
        self.assertEqual(workspace._head(extracted), result["git_commit"])
        subprocess.run(["git", "apply", "--check", str(self.candidate / workspace.PATCH)],
                       cwd=self.base, check=True, capture_output=True)
        with self.assertRaises(FileExistsError):
            workspace.package(self.base, self.candidate, self.archive)

    def test_directory_candidates_produce_only_the_outer_round_zip(self):
        shapes = {"q": [512, 32, 128], "cache": [64, 128]}
        manifest = workspace.seal(self.base, **self.options, input_shapes=shapes)
        canonical = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
        shape_digest = hashlib.sha256(canonical).digest()
        self.assertEqual(manifest["input_shape_sha256"], shape_digest.hex())
        self.assertEqual(manifest["case_sha256"], hashlib.sha256(
            bytes.fromhex(manifest["code_sha256"]) + shape_digest).hexdigest())
        round_dir = self.root / "case-20261207120902"
        baseline = round_dir / "baseline"
        shutil.copytree(self.base, baseline)
        for name in ("grid", "grid+stride"):
            candidate = round_dir / "candidates" / name
            workspace.clone(baseline, candidate, proposal=name, comparison_run="original-run")
            (candidate / "wrapper.py").write_bytes(b"GRID = (8, 2)\n")
            result = workspace.package(baseline, candidate)
            self.assertNotEqual(result["case_sha256"], manifest["case_sha256"])
            self.assertEqual(result["input_shape_sha256"], manifest["input_shape_sha256"])
            self.assertEqual(result["pt_sha256"], manifest["pt_sha256"])
            self.assertIn(b"+GRID", (candidate / workspace.PATCH).read_bytes())
            self.assertEqual(workspace._head(candidate), result["git_commit"])

        with patch.object(workspace, "_publish_file", wraps=workspace._publish_file) as publish:
            archive_path = workspace.archive_round(round_dir)
        staged, destination = publish.call_args.args
        self.assertEqual(staged.parent, destination.parent)
        self.assertEqual(archive_path, round_dir.with_suffix(".zip"))
        self.assertEqual(list(self.root.rglob("*.zip")), [archive_path])
        with zipfile.ZipFile(archive_path) as archive:
            self.assertIsNone(archive.testzip())
            names = archive.namelist()
            self.assertTrue(all(name.startswith(round_dir.name + "/") for name in names))
            self.assertTrue(archive.getinfo(f"{round_dir.name}/").is_dir())
            self.assertTrue(archive.getinfo(f"{round_dir.name}/baseline/").is_dir())
            self.assertIn(f"{round_dir.name}/baseline/.git/HEAD", names)
            for name in ("grid", "grid+stride"):
                prefix = f"{round_dir.name}/candidates/{name}/"
                self.assertTrue(archive.getinfo(prefix).is_dir())
                self.assertIn(prefix + ".git/HEAD", names)
                self.assertIn(prefix + workspace.PATCH, names)
                self.assertIn(prefix + "inputs/case.pt", names)
        with self.assertRaises(FileExistsError):
            workspace.archive_round(round_dir)
        (round_dir / "README.md").write_text("A round update\n", encoding="utf-8")
        self.assertEqual(workspace.archive_round(round_dir, replace=True), archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            self.assertIn(f"{round_dir.name}/README.md", archive.namelist())

    def test_config_only_build_id_stays_the_same(self):
        base_manifest = self.clone()
        (self.candidate / "configs/fixed.json").write_bytes(b'{"num_warps":1}\n')
        edited = workspace.package(self.base, self.candidate, self.archive)
        self.assertEqual(edited["build_sha256"], base_manifest["build_sha256"])
        self.assertIn(b"num_warps", (self.candidate / workspace.PATCH).read_bytes())

    def test_prepares_committed_manual_copy_from_existing_candidate(self):
        round_root = self.root / "case-20261210101200"
        baseline = round_root / "baseline"
        shutil.copytree(self.base, baseline)
        (baseline / "prof.py").write_bytes(b"from wrapper import run as target\n")
        (baseline / "tune_wrapper.py").write_bytes(b"def run():\n    return 1\n")
        self.options["code"].append("tune_wrapper.py")
        base_manifest = workspace.seal(baseline, **self.options, fixed_config_dir="configs")
        base_head = workspace._head(baseline)
        ai = round_root / "candidates" / "ai"
        workspace.clone(baseline, ai, proposal="planned", comparison_run="same-round")
        (ai / "wrapper.py").write_bytes(b"def run():\n    return 2\n")
        ai_manifest = workspace.package(baseline, ai)
        plan = {"phase": "round", "round_id": round_root.name, "candidates": ["ai"],
                "fixed_module": "wrapper", "tune_module": "tune_wrapper",
                "case_commits": {"baseline": base_head, "ai": ai_manifest["git_commit"]}}
        (round_root / "round.json").write_bytes(workspace._json_bytes(plan))

        manual = ai.with_name("hand-tuned")
        shutil.copytree(ai, manual)
        (manual / "prof.py").write_bytes(b"from tune_wrapper import run as target\n")
        with self.assertRaisesRegex(ValueError, "Commit the manual candidate's changes"):
            workspace.begin(manual)
        self.assertEqual(json.loads((manual / workspace.MANIFEST).read_bytes()), ai_manifest)
        (manual / "extra.py").write_bytes(b"VALUE = 3\n")
        (manual / "configs/fixed.json").write_bytes(b'{"num_warps":1}\n')
        first = workspace._commit_sources(manual, ["prof.py", "extra.py"], "Switch to autotuned replay")
        latest = workspace._commit_sources(manual, ["configs/fixed.json"], "Tune configuration\n\nCase-specific notes")

        run = workspace.begin(manual)
        self.assertEqual(run["tuning_mode"], "tuned")
        resealed = workspace.load_verified(manual)
        self.assertEqual(resealed["git_commit"], latest)
        self.assertEqual(resealed["manual"], {
            "name": "hand-tuned", "source_commit": ai_manifest["git_commit"], "mode": "tune",
            "commits": [{"sha": first, "message": "Switch to autotuned replay"},
                        {"sha": latest, "message": "Tune configuration\n\nCase-specific notes"}],
        })
        roles = {file["path"]: file["role"] for file in resealed["required_files"]}
        self.assertEqual(roles["extra.py"], "code")
        self.assertEqual(roles["configs/fixed.json"], "runtime")
        changes = (manual / workspace.PATCH).read_bytes()
        self.assertEqual(resealed["changes_patch_sha256"], hashlib.sha256(changes).hexdigest())
        self.assertEqual(changes, workspace._git(
            manual, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames",
            "--src-prefix=a/", "--dst-prefix=b/", base_head, latest, "--").stdout)
        self.assertEqual(workspace.prepare_manual(manual), resealed)
        self.assertEqual(workspace.load_verified(ai), ai_manifest)
        self.assertEqual(workspace.load_verified(baseline), base_manifest)

        (manual / "output").mkdir()
        workspace.finish(manual, run, {"device": "mock"})
        self.assertEqual(workspace.resume(manual, run["run_id"], "native"), run)
        (manual / "extra.py").write_bytes(b"VALUE = 4\n")
        workspace._commit_sources(manual, ["extra.py"], "Refine manual variant")
        self.assertNotEqual(workspace.begin(manual)["manifest_sha256"], run["manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "cached benchmark does not match"):
            workspace.resume(manual, run["run_id"], "native")

    def test_manual_copy_rejects_different_pt_and_leaves_generated_workspaces_strict(self):
        round_root = self.root / "case-20261210101300"
        baseline = round_root / "baseline"
        shutil.copytree(self.base, baseline)
        (baseline / "prof.py").write_bytes(b"from wrapper import run as target\n")
        base_manifest = workspace.seal(baseline, **self.options, fixed_config_dir="configs")
        base_head = workspace._head(baseline)
        candidate = round_root / "candidates" / "manual"
        shutil.copytree(baseline, candidate)
        plan = {"phase": "round", "round_id": round_root.name, "candidates": [], "fixed_module": "wrapper",
                "tune_module": "tune_wrapper", "case_commits": {"baseline": base_head}}
        (round_root / "round.json").write_bytes(workspace._json_bytes(plan))
        (candidate / "wrapper.py").write_bytes(b"GRID = (4, 8)\n")
        workspace._commit_sources(candidate, ["wrapper.py"], "Manual grid")
        (candidate / "inputs/case.pt").write_bytes(b"different PT")
        with self.assertRaisesRegex(ValueError, "Candidate PT differs"):
            workspace.prepare_manual(candidate)
        self.assertEqual(workspace.load_verified(baseline), base_manifest)
        self.assertFalse((candidate / workspace.PATCH).exists())
        (candidate / "inputs/case.pt").write_bytes(self.files["inputs/case.pt"])
        self.assertEqual(workspace.prepare_manual(candidate)["manual"]["mode"], "native")

        (baseline / "wrapper.py").write_bytes(b"GRID = (4, 8)\n")
        workspace._commit_sources(baseline, ["wrapper.py"], "Edit original baseline")
        with self.assertRaisesRegex(ValueError, "Required file SHA-256 mismatch"):
            workspace.begin(baseline)

    def test_package_commits_the_detailed_message_and_retry_keeps_the_commit(self):
        self.clone()
        (self.candidate / "wrapper.py").write_bytes(b"GRID = (8, 2)\n")
        message = "调整 grid 轴顺序\n\n让相邻 program 共享 KV 页。\n# 核对原有索引覆盖。"
        message_file = self.root / "message.txt"
        message_file.write_text(message, encoding="utf-8")
        command = [sys.executable, str(SCRIPTS / "profile_workspace.py"), "package",
                   str(self.base), str(self.candidate), "--message-file", str(message_file)]
        result = subprocess.run(command, check=True, capture_output=True)
        first = json.loads(result.stdout)
        commit_message = workspace._git(self.candidate, "show", "-s", "--encoding=UTF-8", "--format=%B").stdout
        self.assertEqual(commit_message.decode().rstrip("\n"), message)
        retried = subprocess.run(command, check=True, capture_output=True)
        self.assertEqual(json.loads(retried.stdout), first)

    def test_package_preserves_linear_history_and_allows_a_revert_in_the_next_generation(self):
        self.clone()
        base_head = workspace._head(self.base)
        (self.candidate / "wrapper.py").write_bytes(b"GRID = (8, 2)\n")
        first = workspace._commit_sources(self.candidate, ["wrapper.py"], "Improve grid locality")
        kernel = "kernels/stage one.py"
        (self.candidate / kernel).write_bytes(b"LANES = 32")
        second = workspace._commit_sources(self.candidate, [kernel], "Vectorize a wider tile")
        original_history = workspace._git(self.candidate, "rev-list", "HEAD").stdout.decode().splitlines()

        result = workspace.package(self.base, self.candidate, self.archive)
        self.assertEqual(result["git_commit"], second)
        self.assertEqual(original_history, [second, first, base_head])
        self.assertEqual(workspace._git(self.candidate, "rev-list", "HEAD").stdout.decode().splitlines(), original_history)
        combined = (self.candidate / workspace.PATCH).read_bytes()
        self.assertIn(b"+GRID = (8, 2)", combined)
        self.assertIn(b"+LANES = 32", combined)

        reverted = self.root / "revert-vectorization"
        workspace.clone(self.candidate, reverted, proposal="baseline/S02", comparison_run="combined-run")
        workspace._git(reverted, "-c", "user.name=Test", "-c", "user.email=test@localhost",
                       "revert", "--no-edit", second)
        reverted_manifest = workspace.package(self.candidate, reverted)
        self.assertEqual(reverted_manifest["parent_git_commit"], second)
        self.assertEqual((reverted / kernel).read_bytes(), self.files[kernel])
        self.assertIn(b"+LANES = 16", (reverted / workspace.PATCH).read_bytes())
        next_manifest = workspace.clone(reverted, self.root / "next", proposal="baseline/S03", comparison_run="revert-run")
        self.assertEqual(next_manifest["parent_git_commit"], reverted_manifest["git_commit"])

    def test_precommitted_candidate_cannot_hide_an_out_of_scope_file_in_history(self):
        self.clone()
        outside = self.candidate / "unrelated.py"
        outside.write_bytes(b"unrelated = True\n")
        workspace._commit_sources(self.candidate, [outside.name], "Add an unrelated file")
        workspace._git(self.candidate, "rm", "--quiet", "--", outside.name)
        workspace._git(self.candidate, "-c", "user.name=Test", "-c", "user.email=test@localhost",
                       "commit", "--quiet", "-m", "Remove the unrelated file")
        (self.candidate / "wrapper.py").write_bytes(b"GRID = (8, 2)\n")
        workspace._commit_sources(self.candidate, ["wrapper.py"], "Improve grid locality")
        with self.assertRaisesRegex(ValueError, "tracked scope"):
            workspace.package(self.base, self.candidate)
        self.assertFalse((self.candidate / workspace.PATCH).exists())

    def test_precommitted_candidate_rejects_staged_changes_even_when_worktree_matches_head(self):
        self.clone()
        wrapper = self.candidate / "wrapper.py"
        committed = b"GRID = (8, 2)\n"
        wrapper.write_bytes(committed)
        workspace._commit_sources(self.candidate, [wrapper.name], "Improve grid locality")
        wrapper.write_bytes(b"GRID = (4, 4)\n")
        workspace._git(self.candidate, "add", "--", wrapper.name)
        wrapper.write_bytes(committed)
        with self.assertRaisesRegex(ValueError, "clean tracked worktree and index"):
            workspace.package(self.base, self.candidate)

    def test_packaging_rejects_changed_pt_and_unrelated_parent(self):
        self.clone()
        (self.candidate / "inputs/case.pt").write_bytes(b"other PT")
        with self.assertRaisesRegex(ValueError, "changed the recorded PT"):
            workspace.package(self.base, self.candidate, self.archive)
        self.assertFalse(self.archive.exists())
        other = self.root / "other"
        shutil.copytree(self.base, other)
        manifest_path = other / workspace.MANIFEST
        manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "supplied baseline manifest"):
            workspace.package(other, self.candidate, self.archive)

    def test_finish_binds_environment_and_configs_to_exact_manifest(self):
        manifest = workspace.seal(self.base, **self.options)
        token = workspace.begin(self.base)
        self.assertNotEqual(token["run_id"], workspace.begin(self.base)["run_id"])
        output = self.base / "output"
        (output / "configs").mkdir(parents=True)
        config = output / "configs" / "winner.json"
        config.write_bytes(b'{"num_warps":4}')
        env = {"device": "gfx938", "runtime": {"triton": "fixture"}}
        manifest_path = self.base / workspace.MANIFEST
        original_bytes = manifest_path.read_bytes()
        manifest_path.write_bytes(original_bytes + b"\n")
        with self.assertRaisesRegex(ValueError, "changed after this run started"):
            workspace.finish(self.base, token, env)
        manifest_path.write_bytes(original_bytes)
        run = workspace.finish(self.base, token, env)
        self.assertEqual(run["manifest_sha256"], hashlib.sha256(original_bytes).hexdigest())
        self.assertEqual(run["build_sha256"], manifest["build_sha256"])
        self.assertEqual(run["environment"], env)
        self.assertEqual(run["effective_configs"], [{"path": "output/configs/winner.json",
                                                     "sha256": hashlib.sha256(config.read_bytes()).hexdigest()}])
        with self.assertRaises(FileExistsError):
            workspace.finish(self.base, token, env)

    def test_inventory_rejects_invalid_and_case_alias_paths(self):
        for relative, reason in [("../escape.py", "Invalid portable"), ("/root.py", "Invalid portable"),
                                 ("KERNELS/other.py", "Case-insensitive"), ("output/stale.py", "artifacts"),
                                 ("perf_out/report.csv", "artifacts"), ("perf_out_123/report.csv", "artifacts"),
                                 ("wrapper.py", "Duplicate")]:
            with self.subTest(relative=relative):
                options = {**self.options, "runtime": [*self.options["runtime"], relative]}
                with self.assertRaisesRegex(ValueError, reason):
                    workspace.seal(self.base, **options)
                self.assertFalse((self.base / workspace.MANIFEST).exists())

    def test_prefix_collision_rejects_distinct_full_digests(self):
        prefix = "0123456789ab"
        first = {"build_id": prefix, "build_sha256": prefix + "0" * 52}
        second = {"build_id": prefix, "build_sha256": prefix + "f" * 52}
        workspace.check_build_collision(first, first)
        with self.assertRaisesRegex(ValueError, "prefix collision"):
            workspace.check_build_collision(first, second)

    def test_seal_rejects_crlf_profiling_script(self):
        (self.base / "prof.sh").write_bytes(b"#!/bin/bash\r\npython prof.py\r\n")
        with self.assertRaisesRegex(ValueError, "prof.sh must use LF"):
            workspace.seal(self.base, **self.options)

    def test_package_rolls_back_if_archive_is_claimed(self):
        self.clone()
        manifest_path = self.candidate / workspace.MANIFEST
        original_bytes = manifest_path.read_bytes()
        (self.candidate / "wrapper.py").write_bytes(b"GRID = (8, 2)\n")
        publish_file = workspace._publish_file

        def fail_archive(staged, destination):
            if destination == self.archive:
                raise FileExistsError("another process claimed the archive")
            return publish_file(staged, destination)

        with patch.object(workspace, "_publish_file", side_effect=fail_archive), self.assertRaises(FileExistsError):
            workspace.package(self.base, self.candidate, self.archive)
        self.assertEqual(manifest_path.read_bytes(), original_bytes)
        self.assertFalse((self.candidate / workspace.PATCH).exists())
        self.assertFalse(self.archive.exists())
        commit = workspace._head(self.candidate)
        self.assertNotEqual(commit, workspace._head(self.base))
        retried = workspace.package(self.base, self.candidate, self.archive)
        self.assertEqual(retried["git_commit"], commit)
        self.assertEqual(workspace.load_verified(self.candidate), retried)


if __name__ == "__main__":
    unittest.main()
