import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/kernel-deploy/scripts"))
import release_files as files
sys.path.pop(0)


class ReleaseFilesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "operator library" / "decode"

    def test_fresh_patch_works_on_real_non_repository_directory(self):
        after = {"config/a.json": b'{"config": {}}', "bench_op.py": b"x = 1\r\n", "empty.py": b""}
        self.assertEqual(files.read_files(self.root, after), {})
        change = files.make_patch({}, after)
        self.assertIn(b"diff --git a/config/a.json b/config/a.json", change)
        self.root.mkdir(parents=True)
        for flags, expected in (([], after), (["--reverse"], {})):
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", *flags, "-"],
                           cwd=self.root, input=change, check=True, capture_output=True)
            self.assertEqual(files.read_files(self.root, after), expected)

    def test_incremental_patch_roundtrips_exact_bytes(self):
        before = {"same": b"skip", "a.py": b"line one\r\nline two", "old": b"removed"}
        after = {"same": b"skip", "a.py": b"line one\r\nthree\r\n", "配置/new name.json": b"\x00\xff"}
        # Rebuilding the process environment drops empty Git values on Windows.
        with patch.object(os, "environ", dict(os.environ, GIT_INDEX_FILE=str(self.root / "foreign-index"))):
            change = files.make_patch(before, after)
            self.assertNotIn(b"a/same", change)
            self.assertEqual(files.apply_patch_bytes(before, change), after)
            self.assertEqual(files.apply_patch_bytes(after, change, reverse=True), before)
        self.assertFalse(self.root.exists())
        self.assertEqual(files.make_patch(after, after), b"")
        self.assertEqual(files.apply_patch_bytes(after, b""), after)

    def test_publish_keeps_unmanaged_files_and_checks_unchanged_dependencies(self):
        before = {"main.py": b"old", "utils.py": b"keep", "config/old.json": b"{}"}
        after = {"main.py": b"new", "utils.py": b"keep", "config/new.json": b"{}"}
        files.publish(self.root, {}, before)
        unrelated = self.root / "custom.txt"
        unrelated.write_bytes(b"local")
        files.publish(self.root, before, after)
        names = before.keys() | after.keys()
        self.assertEqual(files.read_files(self.root, names), after)
        files.publish(self.root, after, before)
        self.assertEqual(files.read_files(self.root, names), before)
        (self.root / "utils.py").write_bytes(b"manual edit")
        with self.assertRaisesRegex(ValueError, "utils.py"):
            files.publish(self.root, before, after)
        self.assertEqual(files.read_files(self.root, names), {**before, "utils.py": b"manual edit"})
        self.assertEqual(unrelated.read_bytes(), b"local")

    def test_rollback_restores_replaced_and_deleted_files_and_removes_new_files(self):
        before = {"a": b"orig", "b": b"remove", "z": b"last"}
        after = {"a": b"updated", "config/c": b"new", "z": b"failure"}
        files.publish(self.root, {}, before)
        original = os.replace

        def fail_last(source, destination):
            if destination == self.root / "z":
                raise OSError("simulated rename failure")
            return original(source, destination)

        with patch.object(files.os, "replace", side_effect=fail_last):
            with self.assertRaisesRegex(OSError, "simulated"):
                files.publish(self.root, before, after)
        self.assertEqual(files.read_files(self.root, before), before)
        self.assertEqual({path.name for path in self.root.iterdir()}, set(before))

    def test_recheck_each_file_during_publication(self):
        before, after = {"a": b"1", "b": b"2"}, {"a": b"3", "b": b"4"}
        files.publish(self.root, {}, before)
        original = files._install

        def modify_during_install(path, staged, existed):
            original(path, staged, existed)
            if path.name == "a":
                (self.root / "b").write_bytes(b"external change")

        with patch.object(files, "_install", side_effect=modify_during_install):
            with self.assertRaisesRegex(ValueError, "changed"):
                files.publish(self.root, before, after)
        self.assertEqual(files.read_files(self.root, before), {"a": b"1", "b": b"external change"})

    def test_refuses_unsafe_names_before_any_changes(self):
        for names in [["../other"], ["./a"], ["/foo"], ["a//b"], [r"C:\other"], [".git/config"],
                      ["x/LPT1.txt"], ["a/", "b"], ["A/x", "a/y"], ["a", "a/b"], ["name:stream"]]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                files.publish(self.root, {}, dict.fromkeys(names, b"data"))
        self.assertFalse(self.root.exists())

    def test_links_cannot_redirect_reads_or_writes(self):
        self.root.mkdir(parents=True)
        outside = self.root.parent / "foreign"
        outside.mkdir()
        (outside / "file").write_bytes(b"data")
        link = self.root / "config"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            # Windows may require elevated rights for creating symlinks.
            # Simulate a directory junction's lstat when that privilege is absent.
            link.mkdir()
            original = Path.lstat

            def junction(path):
                if path == link:
                    return SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                           st_mode=stat.S_IFDIR)
                return original(path)

            self.enterContext(patch.object(Path, "lstat", junction))
        for root, name in ((self.root, "config/file"), (link, "file"), (link / "subdir", "file")):
            with self.subTest(root=root):
                with self.assertRaises(ValueError):
                    files.read_files(root, [name])
                with self.assertRaises(ValueError):
                    files.publish(root, {}, {name: b"new"})
        self.assertEqual((outside / "file").read_bytes(), b"data")

    def test_patch_cannot_create_symlinks(self):
        change = (b"diff --git a/link b/link\nnew file mode 120000\n--- /dev/null\n+++ b/link\n"
                  b"@@ -0,0 +1 @@\n+../outside\n\\ No newline at end of file\n")
        with self.assertRaises(ValueError):
            files.apply_patch_bytes({}, change)


if __name__ == "__main__":
    unittest.main()
