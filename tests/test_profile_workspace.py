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
            "config/fixed.json": b'{"num_warps":4}\n',
        }
        for name, data in self.files.items():
            file = self.base / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        self.options = {"operator": "test-op", "entry": "run", "pt": "inputs/case.pt",
                        "code": ["wrapper.py", "kernels/stage one.py"],
                        "runtime": ["prof.sh", "prof.py", "config/fixed.json"]}
        self.candidate = self.root / "candidate"
        self.archive = self.root / "candidate.zip"

    def clone(self):
        base_manifest = workspace.seal(self.base, **self.options)
        workspace.clone(self.base, self.candidate, proposal="baseline/S01", comparison_run="original-run")
        return base_manifest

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

    def test_clone_and_package_keep_only_runtime_files(self):
        (self.base / "output").mkdir()
        (self.base / "output" / "prior.perf").write_bytes(b"ignored")
        (self.base / "output_20261128.tar.gz").write_bytes(b"ignored")
        base_manifest = self.clone()
        self.assertFalse((self.candidate / "output").exists())
        (self.candidate / "kernels/stage one.py").write_bytes(b"LANES = 32")
        result = workspace.package(self.base, self.candidate, self.archive)
        self.assertNotEqual(result["build_id"], base_manifest["build_id"])
        self.assertEqual(result["pt_sha256"], base_manifest["pt_sha256"])
        self.assertEqual(result["proposal_id"], "baseline/S01")
        self.assertEqual(workspace.load_verified(self.candidate), result)
        self.assertEqual(workspace.load_verified(self.base), base_manifest)
        with zipfile.ZipFile(self.archive) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(set(archive.namelist()), {*self.files, workspace.MANIFEST, workspace.PATCH})
            self.assertEqual(archive.read("inputs/case.pt"), self.files["inputs/case.pt"])
            self.assertEqual(archive.read(workspace.PATCH), (self.candidate / workspace.PATCH).read_bytes())
            extracted = self.root / "unzipped"
            archive.extractall(extracted)
        self.assertEqual(workspace.load_verified(extracted), result)
        if shutil.which("git"):
            subprocess.run(["git", "apply", "--check", str(self.candidate / workspace.PATCH)],
                           cwd=self.base, check=True, capture_output=True)
        with self.assertRaises(FileExistsError):
            workspace.package(self.base, self.candidate, self.archive)

    def test_config_only_build_id_stays_the_same(self):
        base_manifest = self.clone()
        (self.candidate / "config/fixed.json").write_bytes(b'{"num_warps":1}\n')
        edited = workspace.package(self.base, self.candidate, self.archive)
        self.assertEqual(edited["build_sha256"], base_manifest["build_sha256"])
        self.assertIn(b"num_warps", (self.candidate / workspace.PATCH).read_bytes())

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


if __name__ == "__main__":
    unittest.main()
