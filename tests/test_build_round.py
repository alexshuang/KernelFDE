import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
sys.path.insert(0, str(SCRIPTS))
from build_round import _commit_diff, build_round, workspace


class BuildRoundTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pt_name = "inputs/example-01234567abcd.pt"
        self.baseline = self.seal_source("source", "example")
        self.start_commit = workspace._head(self.baseline)
        self.manifest = (self.baseline / workspace.MANIFEST).read_bytes()

    def seal_source(self, name, operator):
        source = self.root / name
        (source / "inputs").mkdir(parents=True)
        (source / self.pt_name).write_bytes(b"recorded input")
        for name in ("one", "two"):
            (source / f"{name}.py").write_bytes(b"x = 1\n")
        (source / "prof.sh").write_bytes(b"#!/usr/bin/env bash\nexit 0\n")
        workspace.seal(source, operator=operator, entry="compute", pt=self.pt_name,
                       code=["one.py", "two.py"], runtime=["prof.sh"])
        return source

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

    def test_legacy_baseline_and_manual_diff_migrate_only_config_paths(self):
        source = self.root / "legacy"
        (source / "inputs").mkdir(parents=True)
        (source / self.pt_name).write_bytes(b"recorded input")
        (source / "one.py").write_bytes(b"x = 1\n")
        (source / "two.py").write_bytes(b'_CONFIG_DIR = Path(__file__).resolve().parent / "config"\n')
        (source / "prof.sh").write_bytes(b"#!/usr/bin/env bash\nexit 0\n")
        old = "config/work/work-device=gfx938_cu72.json"
        new = "configs/work/work-device=gfx938_cu72.json"
        (source / old).parent.mkdir(parents=True)
        (source / old).write_bytes(b'{"config": {}}\n')
        workspace.seal(source, operator="example", entry="compute", pt=self.pt_name, code=["one.py", "two.py"],
                       runtime=["prof.sh", old], fixed_config_dir="config")
        head = workspace._head(source)
        # The unchanged context of this patch still contains the legacy loader.
        module = source / "two.py"
        original = module.read_bytes()
        module.write_bytes(original + b'flag = "config/unchanged"\n')
        (self.root / "flag.patch").write_bytes(workspace._git(source, "diff", "--", module.name).stdout)
        module.write_bytes(original)
        spec = self.spec([dict(name="one", proposal_id="one", text="Add flag", patch="flag.patch")])
        result = build_round(source, spec, self.root / "rounds", stamp="20261207165000")
        base = Path(result["directory"]) / "baseline"
        for case in (base, base.parent / "candidates/one"):
            self.assertEqual(workspace.load_verified(case)["fixed_config_dir"], "configs")
            self.assertEqual((case / new).read_bytes(), (source / old).read_bytes())
            self.assertFalse((case / "config").exists())
            self.assertIn(b'/ "configs"', (case / "two.py").read_bytes())
        self.assertEqual(workspace._head(source), head)
        self.assertIn(b'flag = "config/unchanged"', (base.parent / "candidates/one/two.py").read_bytes())
        self.assertIn(b'/ "config"', (source / "two.py").read_bytes())
        (source / old).write_bytes(b'{"config": {"key": {"num_warps": 4}}}\n')
        (source / "one.py").write_bytes(b'x = "config/unchanged"\n')
        changed = workspace._commit_sources(source, [old, "one.py"], "Update launch")
        patch = _commit_diff(source, head, changed, config_root="config")
        workspace._git(base, "apply", "--3way", "--index", "-", stdin=patch)
        self.assertEqual((base / new).read_bytes(), (source / old).read_bytes())
        self.assertEqual((base / "one.py").read_bytes(), (source / "one.py").read_bytes())
        self.assertFalse((base / "config").exists())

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

    def test_output_parent_keeps_its_operator_with_or_without_expanded_delivery(self):
        change = self.patch("one", 2)
        spec = self.spec([dict(name="one", proposal_id="one", text="Change one", patch=change.name)])
        parent = self.root / "existing-operator"
        first = build_round(self.baseline, spec, parent, stamp="20261207165000")
        other = self.seal_source("other-source", "project.operator.compute")

        def snapshot():
            return {path.relative_to(parent): path.read_bytes() for path in parent.rglob("*") if path.is_file()}

        original_delivery = Path(first["directory"])
        for archive_only in (False, True):
            with self.subTest(archive_only=archive_only):
                if archive_only:
                    original_delivery.rename(self.root / original_delivery.name)
                before = snapshot()
                with self.assertRaisesRegex(ValueError, r"belongs to 'example'.*'project\.operator\.compute'"):
                    build_round(other, spec, parent, stamp="20261207165100")
                self.assertEqual(snapshot(), before)
                self.assertEqual(sorted(item.name for item in parent.iterdir()),
                                 sorted({path.parts[0] for path in before}))

        repeat = build_round(self.baseline, spec, parent, stamp="20261207165100")
        separate = build_round(other, spec, self.root / "new-operator", stamp="20261207165100")
        self.assertEqual(repeat["baseline"]["operator"], "example")
        self.assertEqual(separate["baseline"]["operator"], "project.operator.compute")
        self.assertEqual(repeat["baseline"]["entry"], separate["baseline"]["entry"])

    def test_return_tar_on_its_own_protects_the_output_operator(self):
        change = self.patch("one", 2)
        spec = self.spec([dict(name="one", proposal_id="one", text="Change one", patch=change.name)])
        parent = self.root / "tar-operator"
        parent.mkdir()
        round_name = "01234567abcd-20261207165000"
        archive = parent / f"{round_name}-return.tar.gz"
        with tarfile.open(archive, "w:gz") as returned:
            returned.add(self.baseline / workspace.MANIFEST, f"{round_name}/baseline/{workspace.MANIFEST}")
            returned.add(self.baseline / self.pt_name, f"{round_name}/baseline/{self.pt_name}")
        before = archive.read_bytes()
        other = self.seal_source("other-source", "project.operator.compute")

        with (patch.object(tarfile.TarFile, "extractall", side_effect=AssertionError("No extraction")),
              patch.object(tarfile.TarFile, "extract", side_effect=AssertionError("No extraction"))):
            with self.assertRaisesRegex(ValueError, r"belongs to 'example'.*'project\.operator\.compute'"):
                build_round(other, spec, parent, stamp="20261207165100")
        self.assertEqual(list(parent.iterdir()), [archive])
        self.assertEqual(archive.read_bytes(), before)

    def test_round_rechecks_the_staged_operator_before_publication(self):
        change = self.patch("one", 2)
        spec = self.spec([dict(name="one", proposal_id="one", text="Change one", patch=change.name)])
        other = self.seal_source("replacement-source", "project.operator.compute")
        parent = self.root / "output"
        copy_baseline = workspace.copy_baseline

        def copy_replaced_source(_source, destination, *, standalone):
            return copy_baseline(other, destination, standalone=standalone)

        with patch.object(workspace, "copy_baseline", side_effect=copy_replaced_source):
            with self.assertRaisesRegex(ValueError, r"belongs to 'project\.operator\.compute'.*'example'"):
                build_round(self.baseline, spec, parent, stamp="20261207165000")
        self.assertEqual(list(parent.iterdir()), [])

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
