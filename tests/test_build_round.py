import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
sys.path.insert(0, str(SCRIPTS))
from build_round import build_round, workspace


class BuildRoundTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.baseline = self.root / "source"
        self.baseline.mkdir()
        (self.baseline / "inputs").mkdir()
        self.pt_name = "inputs/example-01234567abcd.pt"
        (self.baseline / self.pt_name).write_bytes(b"recorded input")
        for name in ("one", "two"):
            (self.baseline / f"{name}.py").write_bytes(b"x = 1\n")
        (self.baseline / "prof.sh").write_bytes(b"#!/usr/bin/env bash\nexit 0\n")
        workspace.seal(self.baseline, operator="example", entry="compute", pt=self.pt_name,
                       code=["one.py", "two.py"], runtime=["prof.sh"])
        self.start_commit = workspace._head(self.baseline)
        self.manifest = (self.baseline / workspace.MANIFEST).read_bytes()

    def patch(self, name, value):
        (self.baseline / f"{name}.py").write_bytes(f"x = {value}\n".encode())
        change = workspace._git(self.baseline, "diff", "--binary", "--", f"{name}.py").stdout
        (self.baseline / f"{name}.py").write_bytes(b"x = 1\n")
        file = self.root / f"{name}.patch"
        file.write_bytes(change)
        return file

    def spec(self, plans, *, combined=None):
        path = self.root / "round.json"
        spec = {"comparison_run_id": "same-round", "candidates": plans}
        if combined:
            spec["combined_proposal_id"] = combined
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def test_round_preserves_inputs_and_independent_commits(self):
        plans = [dict(name=name, proposal_id=f"suggestion-{name}", text=f"修改 {name}", patch=self.patch(name, value).name)
                 for name, value in (("one", 2), ("two", 3))]
        (self.baseline / "output").mkdir()
        (self.baseline / "output/old.perf").write_bytes(b"prior sampling")
        parent = self.root / "output/optimization/decode_attention_fwd"
        result = build_round(self.baseline, self.spec(plans, combined="combined"), parent,
                             stamp="20261207165000")
        delivery = Path(result["directory"])
        self.assertEqual(delivery.name, "01234567abcd-20261207165000")
        self.assertTrue((delivery / "run_round.py").is_file())
        self.assertTrue((delivery / "hbm_bandwidth.py").is_file())
        self.assertIn("--hbm-bandwidth", (delivery / "README.md").read_text(encoding="utf-8"))
        self.assertEqual((delivery / "baseline" / workspace.MANIFEST).read_bytes(), self.manifest)
        self.assertEqual((self.baseline / workspace.MANIFEST).read_bytes(), self.manifest)
        self.assertEqual(workspace._head(self.baseline), self.start_commit)
        self.assertFalse((delivery / "baseline/output").exists())
        baseline_pt = delivery / "baseline" / self.pt_name
        self.assertFalse(baseline_pt.is_symlink())
        expected_link = "../../../baseline/inputs/example-01234567abcd.pt"
        for name in ("one", "two", "full_opts"):
            case = delivery / "candidates" / name
            actual = workspace.load_verified(case)
            self.assertEqual(actual, result["candidates"][name]["manifest"])
            self.assertEqual(actual["parent_git_commit"], self.start_commit)
            self.assertEqual(actual["comparison_run_id"], "same-round")
            self.assertIs(actual["shared_input"], True)
            pt = case / self.pt_name
            self.assertTrue(pt.samefile(baseline_pt))
            if os.name != "nt" or pt.is_symlink():
                self.assertEqual(pt.readlink().as_posix(), expected_link)
            self.assertGreater((case / "changes.patch").stat().st_size, 0)
        combined = delivery / "candidates/full_opts"
        chain = result["candidates"]["full_opts"]["commits"]
        self.assertEqual(len(chain), 2)
        self.assertEqual(workspace._git(combined, "log", "--reverse", "--format=%s", "--encoding=UTF-8",
                                        f"{self.start_commit}..HEAD").stdout.decode().splitlines(),
                         ["优化详情：修改 one", "优化详情：修改 two"])
        with ZipFile(result["archive"]) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn(f"{delivery.name}/candidates/full_opts/.git/HEAD", archive.namelist())
            self.assertEqual(archive.read(f"{delivery.name}/hbm_bandwidth.py"),
                             (SCRIPTS / "hbm_bandwidth.py").read_bytes())
            self.assertEqual(archive.read(f"{delivery.name}/baseline/{self.pt_name}"), b"recorded input")
            for name in ("one", "two", "full_opts"):
                member = archive.getinfo(f"{delivery.name}/candidates/{name}/{self.pt_name}")
                self.assertEqual(member.create_system, 3)
                self.assertTrue(stat.S_ISLNK(member.external_attr >> 16))
                self.assertEqual(archive.read(member), expected_link.encode())
            extracted = self.root / "extracted"
            archive.extractall(extracted)
        restored_round = extracted / delivery.name
        restored_pt = restored_round / "baseline" / self.pt_name
        for name in ("one", "two", "full_opts"):
            case = restored_round / "candidates" / name
            pt = case / self.pt_name
            # Cover text markers from Python ZIP extraction, absent entries, and TAR copies.
            if name == "two":
                pt.unlink()
            elif name == "full_opts":
                pt.write_bytes(b"wrong PT")
                with self.assertRaisesRegex(ValueError, "Candidate PT differs"):
                    workspace.load_verified(case)
                pt.write_bytes(restored_pt.read_bytes())
            self.assertEqual(workspace.load_verified(case), result["candidates"][name]["manifest"])
            workspace.begin(case)
            self.assertTrue(pt.samefile(restored_pt))
            if os.name != "nt" or pt.is_symlink():
                self.assertEqual(pt.readlink().as_posix(), expected_link)
        restored_pt.write_bytes(b"modified canonical PT")
        with self.assertRaisesRegex(ValueError, "Required file SHA-256 mismatch"):
            workspace.load_verified(restored_round / "candidates/one")
        workspace._git(combined, "-c", "user.name=Test", "-c", "user.email=test@example.test",
                       "revert", "--no-edit", chain[0])
        standalone_archive = self.root / "standalone.zip"
        workspace.package(delivery / "baseline", combined, standalone_archive)
        with ZipFile(standalone_archive) as archive:
            self.assertTrue(stat.S_ISREG(archive.getinfo(self.pt_name).external_attr >> 16))
            self.assertEqual(archive.read(self.pt_name), b"recorded input")
            archive.extractall(self.root / "standalone")
        self.assertNotIn("shared_input", workspace.load_verified(self.root / "standalone"))
        self.assertEqual((combined / "one.py").read_bytes(), b"x = 1\n")
        self.assertEqual((combined / "two.py").read_bytes(), b"x = 3\n")
        next_baseline = self.root / "next"
        reused = workspace.copy_baseline(combined, next_baseline, standalone=True)
        self.assertIsNone(reused["proposal_id"])
        self.assertIsNone(reused["comparison_run_id"])
        self.assertNotIn("parent_git_commit", reused)
        self.assertNotIn("shared_input", reused)
        self.assertFalse((next_baseline / self.pt_name).samefile(baseline_pt))
        self.assertEqual(workspace._head(next_baseline), workspace._head(combined))
        self.assertEqual(workspace.load_verified(combined)["proposal_id"], "combined")
        self.assertEqual(len(list(parent.iterdir())), 2)

    def test_invalid_patch_leaves_no_published_round(self):
        addition = self.root / "bad.patch"
        addition.write_bytes(b"diff --git a/untracked.py b/untracked.py\nnew file mode 100644\n"
                             b"--- /dev/null\n+++ b/untracked.py\n@@ -0,0 +1 @@\n+extra = True\n")
        plan = dict(name="outside", proposal_id="bad", text="Outside the manifest", patch=str(addition))
        parent = self.root / "output"
        with self.assertRaisesRegex(ValueError, "outside the profiling manifest"):
            build_round(self.baseline, self.spec([plan]), parent, stamp="20261207165000")
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual((self.baseline / workspace.MANIFEST).read_bytes(), self.manifest)


if __name__ == "__main__":
    unittest.main()
