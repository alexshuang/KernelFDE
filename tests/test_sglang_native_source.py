"""Host-only checks of source pinning and device-side imports using a fixture."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
SPEC = importlib.util.spec_from_file_location("module_source", ASSETS / "module_source.py")
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)
MODULE = "sglang.srt.models.example"
CODE = """class Example:
    def forward(self, hidden_states, *, forward_batch):
        return hidden_states, forward_batch
"""


class NativeSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        package = self.root / "python/sglang"
        self.file = package / "srt/models/example.py"
        self.file.parent.mkdir(parents=True)
        (package / "__init__.py").write_bytes(b"__version__ = '0.5.18+das'\n")
        (package / "srt/__init__.py").touch()
        (self.file.parent / "__init__.py").touch()
        self.file.write_bytes(CODE.encode())
        self.native = dict(module=MODULE, class_name="Example",
                           source=source.SourceTree(self.root).describe(MODULE, "Example"))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.dict(os.environ, SGLANG_ROOT=str(self.root)))
        self.enterContext(patch.dict(sys.modules))
        for key in list(sys.modules):
            if key == "sglang" or key.startswith("sglang."):
                del sys.modules[key]

    def test_ast_only(self):
        self.file.write_text("raise RuntimeError('must not import')\n" + CODE, encoding="utf-8")
        tree = source.SourceTree(self.root / "python")
        info = tree.describe(MODULE, "Example")
        self.assertEqual(info["class_line"], 2)
        self.assertEqual(info["forward_line"], 3)
        self.assertEqual(info["forward_args"], ["hidden_states", "forward_batch"])
        self.assertEqual(info["sha256"], tree.describe_file(MODULE)["sha256"])
        self.assertNotIn(MODULE, sys.modules)
        with self.assertRaisesRegex(ValueError, "native class"):
            tree.describe(MODULE, "NotPresent")
        for bad in ("os", "sglang..models", "sglang.srt/../../other", "sglang.unknown"):
            with self.assertRaises(ValueError):
                tree.describe_file(bad)

    def test_git_ref_does_not_read_working_copy(self):
        rev = "a" * 40
        self.file.write_text("class Different: pass", encoding="utf-8")
        git_outputs = [subprocess.CompletedProcess([], 0, stdout=data)
                       for data in (rev.encode(), CODE.encode())]
        with patch.object(subprocess, "run", side_effect=git_outputs) as git:
            tree = source.SourceTree(self.root, "HEAD")
            info = tree.describe(MODULE, "Example")
        self.assertEqual(git.call_args_list[0].args[0][-2:], ["--end-of-options", "HEAD^{commit}"])
        self.assertEqual(git.call_args_list[1].args[0][-1], rev + ":" + info["path"])
        self.assertEqual(info["revision"], rev)
        self.assertEqual(info["sha256"], self.native["source"]["sha256"])
        with self.assertRaisesRegex(ValueError, "native forward"):
            source.SourceTree(self.root).describe(MODULE, "Different")
        err = subprocess.CalledProcessError(128, ["git"], stderr=b"invalid revision")
        with patch.object(subprocess, "run", side_effect=err):
            with self.assertRaisesRegex(ValueError, "invalid revision"):
                source.SourceTree(self.root, "--invalid")

    def test_original_class_and_forward_from_selected_root(self):
        self.file.write_bytes(CODE.replace("\n", "\r\n").encode())
        source.bootstrap()
        cls, evidence = source.load_native(self.native)
        self.assertIs(cls, sys.modules[MODULE].Example)
        self.assertEqual(cls().forward(7, forward_batch=5), (7, 5))
        self.assertEqual(evidence["forward"], MODULE + ".Example.forward")
        self.assertEqual(Path(evidence["file"]), self.file)
        self.assertEqual(evidence["sglang_version"], "0.5.18+das")
        self.assertEqual(sys.path.count(str(self.root / "python")), 1)
        del os.environ["SGLANG_ROOT"]
        self.assertIs(source.load_native(self.native)[0], cls)

    def test_wrong_version_and_forward_substitution(self):
        cls, _ = source.load_native(self.native)
        with patch.object(sys.modules["sglang"], "__version__", "0.5.180"):
            with self.assertRaisesRegex(NotImplementedError, "expected SGLang"):
                source.load_native(self.native)
        with patch.object(cls, "forward", lambda self: None):
            with self.assertRaisesRegex(NotImplementedError, "unexpected forward"):
                source.load_native(self.native)

    def test_source_mismatch_fails_before_importing_model(self):
        self.file.write_bytes(CODE.encode() + b"raise RuntimeError('unexpected import')\n")
        with self.assertRaisesRegex(NotImplementedError, "sha256"):
            source.load_native(self.native)
        with self.assertRaisesRegex(NotImplementedError, "missing"):
            source.load_native(dict(self.native, source=None))
        self.assertNotIn(MODULE, sys.modules)

    def test_different_package_already_loaded(self):
        source.bootstrap()
        import sglang
        with patch.object(sglang, "__file__", str(self.root / "different/sglang/__init__.py")):
            with self.assertRaisesRegex(NotImplementedError, "already imported"):
                source.load_native(self.native)
