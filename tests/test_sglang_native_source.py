"""Host-only checks of SGLang source compatibility and device-side imports."""

import importlib.util
import json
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
GLM_LAYER = """class DeepseekV2DecoderLayer:
    def forward(self, positions, hidden_states, forward_batch, residual, zero_allocator):
        return hidden_states
"""
STACK_LAYER = ("from sglang.srt.layers.layer_boundary import append_stages\n"
               + GLM_LAYER.replace("residual, ", ""))
GLM_REGISTRY = """from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
class Glm4MoeForCausalLM: pass
class GlmMoeDsaForCausalLM(DeepseekV2ForCausalLM): pass
class GlmMoeDsaForCausalLMNextN(DeepseekV3ForCausalLMNextN): pass
EntryClass = [Glm4MoeForCausalLM, GlmMoeDsaForCausalLM, GlmMoeDsaForCausalLMNextN]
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
        # Restoring the entire environment can drop empty-valued variables on
        # Windows. Other tests use Git configuration that includes such keys.
        if "SGLANG_ROOT" in os.environ:
            self.addCleanup(os.environ.__setitem__, "SGLANG_ROOT", os.environ["SGLANG_ROOT"])
        else:
            self.addCleanup(os.environ.pop, "SGLANG_ROOT", None)
        os.environ["SGLANG_ROOT"] = str(self.root)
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
        self.assertEqual(evidence["match"], "exact")
        self.assertEqual(evidence["expected_sha256"], evidence["sha256"])
        self.assertEqual(sys.path.count(str(self.root / "python")), 1)
        del os.environ["SGLANG_ROOT"]
        self.assertIs(source.load_native(self.native)[0], cls)

    def test_runtime_class_and_forward_substitution(self):
        cls, _ = source.load_native(self.native)
        with patch.object(sys.modules[MODULE], "Example", type("Example", (), {"forward": cls.forward})):
            with self.assertRaises(NotImplementedError):
                source.load_native(self.native)
        with patch.object(cls, "forward", lambda self: None):
            with self.assertRaisesRegex(NotImplementedError, "unexpected forward"):
                source.load_native(self.native)

    def test_platform_alias_and_imported_forward_owner(self):
        mixin = self.file.with_name("mixin.py")
        mixin.write_text("class NonCuda:\n    def forward(self, hidden, prev=None): return hidden\n",
                         encoding="utf-8")
        self.file.write_text(
            "from sglang.srt.models.mixin import NonCuda\n"
            "_is_cuda = False\n"
            "class Cuda:\n    def forward(self, hidden): return hidden\n"
            "class Platform(NonCuda): pass\n"
            "Example = Cuda if _is_cuda else Platform\n", encoding="utf-8")
        descriptor = source.SourceTree(self.root).describe(MODULE, "Example")
        self.assertEqual(descriptor["variants"]["platform"]["forward_args"], ["hidden", "prev"])
        self.assertEqual(descriptor["variants"]["cuda"]["forward_args"], ["hidden"])
        native = dict(self.native, source=descriptor)
        cls, evidence = source.load_native(native)
        self.assertEqual(cls.__name__, "Platform")
        self.assertEqual(evidence["forward"], "sglang.srt.models.mixin.NonCuda.forward")
        imported = sys.modules[MODULE]
        with patch.object(imported, "Example", imported.Cuda):
            with self.assertRaisesRegex(NotImplementedError, "unexpected platform class"):
                source.load_native(native)
            with patch.object(imported, "_is_cuda", True):
                self.assertEqual(source.load_native(native)[1]["actual_class"], "Cuda")
        mixin.write_text(mixin.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
        with self.assertWarns(RuntimeWarning):
            _, changed = source.load_native(native)
        self.assertEqual(changed["variants"]["platform"]["sha256"],
                         source.SourceTree(self.root).describe_file("sglang.srt.models.mixin")["sha256"])
        self.assertEqual(changed["actual_class"], "Platform")

    def test_generation_revision_and_version_do_not_restrict_device(self):
        rev = "f0de515110" + "a" * 30
        descriptor = dict(self.native["source"], version="git:" + rev, revision=rev)
        source.bootstrap()
        import sglang
        for generation in (self.native["source"], descriptor):
            with self.subTest(generation=generation["version"]):
                version = "0.5.23.dev45+gdeadbeef"
                with patch.object(sglang, "__version__", version):
                    _, evidence = source.load_native(dict(self.native, source=generation))
                self.assertEqual(evidence["sglang_version"], version)
                self.assertEqual(evidence["match"], "exact")

    def test_device_metadata_tracks_moved_class_and_extra_optional_argument(self):
        updated = "# new build\n" + CODE.replace("forward_batch):", "forward_batch, extra=None):")
        self.file.write_bytes(updated.encode())
        generated = self.native["source"].copy()
        with self.assertWarns(RuntimeWarning):
            cls, evidence = source.load_native(self.native)
        self.assertEqual(cls().forward(7, forward_batch=5), (7, 5))
        self.assertEqual(evidence["actual_class"], "Example")
        self.assertEqual(evidence["match"], "compatible")
        self.assertEqual(evidence["expected_sha256"], generated["sha256"])
        self.assertEqual(evidence["sha256"], source.SourceTree(self.root).describe_file(MODULE)["sha256"])
        self.assertEqual(evidence["class_line"], 2)
        self.assertEqual(evidence["forward_line"], 3)
        self.assertEqual(evidence["actual_forward_line"], 3)
        self.assertEqual(evidence["forward_args"], ["hidden_states", "forward_batch", "extra"])
        self.assertEqual(self.native["source"], generated)

    def test_incompatible_forward_rejected_before_importing_model(self):
        for args in ("hidden_states, *, forward_batch", "self, *, forward_batch",
                     "self, hidden_states", "self, hidden_states, extra, *, forward_batch",
                     "self, hidden_states, residual, *, forward_batch",
                     "self, hidden_states, *, forward_batch, extra"):
            with self.subTest(args=args):
                updated = CODE.replace("self, hidden_states, *, forward_batch", args)
                self.file.write_bytes(updated.encode())
                with self.assertRaises(NotImplementedError):
                    source.load_native(self.native)
                self.assertNotIn(MODULE, sys.modules)

    def test_missing_or_unusable_source_rejected_before_importing_model(self):
        with self.assertRaisesRegex(NotImplementedError, "missing"):
            source.load_native(dict(self.native, source=None))
        for contents in (None, b"class Example(", b"class Missing: pass\n", b"class Example: pass\n"):
            with self.subTest(contents=contents):
                if contents is None:
                    self.file.unlink()
                else:
                    self.file.write_bytes(contents)
                with self.assertRaises(NotImplementedError):
                    source.load_native(self.native)
                self.assertNotIn(MODULE, sys.modules)

    def _glm_native(self, layer_code=GLM_LAYER):
        layer = "sglang.srt.models.deepseek_v2"
        name = "DeepseekV2DecoderLayer"
        parent = "sglang.srt.models.glm4_moe"
        backend = "sglang.srt.layers.attention.dsa_backend"
        self.file.with_name("deepseek_v2.py").write_bytes(layer_code.encode())
        self.file.with_name("glm4_moe.py").write_bytes(GLM_REGISTRY.encode())
        dsa = self.file.parents[1] / "layers/attention/dsa_backend.py"
        dsa.parent.mkdir(parents=True)
        dsa.write_bytes(b"class DSABackend: pass\n")
        tree = source.SourceTree(self.root)
        return dict(module=layer, class_name=name, source=tree.describe(layer, name),
                    parent_module=parent, parent_source=tree.describe_file(parent),
                    backend_source=tree.describe_file(backend),
                    params={"architectures": ["GlmMoeDsaForCausalLM"]})

    def test_glm_unrelated_parent_change_warns_and_records_both_hashes(self):
        native = self._glm_native()
        parent = self.file.with_name("glm4_moe.py")
        parent.write_bytes(GLM_REGISTRY.replace("ForCausalLM: pass", "ForCausalLM: extra = 1").encode())
        expected = native["parent_source"]["sha256"]
        actual = source.SourceTree(self.root).describe_file(native["parent_module"])["sha256"]
        self.assertNotEqual(actual, expected)
        for arch in ("GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"):
            with self.subTest(arch=arch):
                native["params"]["architectures"] = [arch]
                with self.assertWarnsRegex(RuntimeWarning, "glm4_moe.py"):
                    cls, evidence = source.load_native(native)
                self.assertIs(cls, sys.modules[native["module"]].DeepseekV2DecoderLayer)
                self.assertNotIn(native["parent_module"], sys.modules)
                record = evidence["parent_source"]
                self.assertEqual(record["match"], "compatible")
                self.assertEqual(record["expected_sha256"], expected)
                self.assertEqual(record["sha256"], actual)
                self.assertEqual(evidence["backend_source"]["match"], "exact")
                self.assertEqual(evidence["backend_source"]["expected_sha256"],
                                 native["backend_source"]["sha256"])

    def test_glm_accepts_decoder_and_backend_edits_and_reports_actual_hashes(self):
        native = self._glm_native()
        for role in ("source", "backend_source"):
            path = self.root / native[role]["path"]
            path.write_bytes(b"# device edits\n" + path.read_bytes())
        with self.assertWarns(RuntimeWarning):
            _, evidence = source.load_native(native)
        tree = source.SourceTree(self.root)
        for role in ("source", "backend_source", "parent_source"):
            record = evidence if role == "source" else evidence[role]
            self.assertEqual(record["match"], "exact" if role == "parent_source" else "compatible")
            self.assertEqual(record["expected_sha256"], native[role]["sha256"])
            self.assertEqual(record["sha256"], tree.describe_file(native[role]["module"])["sha256"])

    def test_glm_supports_layer_stack_transition_with_residual_handoff(self):
        native = self._glm_native()
        boundary = self.file.parents[1] / "layers/layer_boundary.py"
        boundary.write_bytes(b"append_stages = None\n")
        (self.root / native["source"]["path"]).write_bytes(STACK_LAYER.encode())
        with self.assertWarns(RuntimeWarning):
            _, evidence = source.load_native(native)
        self.assertTrue(evidence["layer_stack"])
        self.assertNotIn("residual", evidence["forward_args"])
        self.assertEqual(evidence["match"], "compatible")

    def test_glm_generated_with_layer_stack_supports_legacy_device(self):
        native = self._glm_native(STACK_LAYER)
        (self.root / native["source"]["path"]).write_bytes(GLM_LAYER.encode())
        with self.assertWarns(RuntimeWarning):
            _, evidence = source.load_native(native)
        self.assertFalse(evidence.get("layer_stack"))
        self.assertIn("residual", evidence["forward_args"])
        self.assertEqual(evidence["match"], "compatible")

    def test_glm_requires_readable_parent_and_backend(self):
        native = self._glm_native()
        for role in ("parent_source", "backend_source"):
            path = self.root / native[role]["path"]
            original = path.read_bytes()
            with self.subTest(role=role):
                path.unlink()
                with self.assertRaises(NotImplementedError):
                    source.load_native(native)
                path.write_bytes(b"class Broken(")
                with self.assertRaises(NotImplementedError):
                    source.load_native(native)
                self.assertNotIn(native["module"], sys.modules)
            path.write_bytes(original)

    def test_sheet_preflight_uses_selected_root_without_importing_sglang(self):
        native = self._glm_native()
        (self.root / "python/sglang/__init__.py").write_bytes(b"raise RuntimeError('unexpected import')")
        sheet = self.root / "decode_shape.json"
        sheet.write_text(json.dumps({"cases": [{"id": "r30_target_verify", "native": native}]}),
                         encoding="utf-8")
        cmd = [sys.executable, "-B", str(ASSETS / "module_source.py"), str(sheet)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("r30_target_verify", result.stdout)
        self.assertIn(native["source"]["sha256"], result.stdout)
        for role in ("source", "backend_source", "parent_source"):
            path = self.root / native[role]["path"]
            path.write_bytes(b"# changed\n" + path.read_bytes())
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("compatible", result.stdout)
        for role, content in (("source", b"class Missing: pass\n"), ("source", b"class Broken("),
                              ("backend_source", b"class Broken(")):
            with self.subTest(role=role, content=content):
                path = self.root / native[role]["path"]
                original = path.read_bytes()
                path.write_bytes(content)
                result = subprocess.run(cmd, capture_output=True, text=True)
                path.write_bytes(original)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("unexpected import", result.stderr)

    def test_non_glm_parent_accepts_compatible_edits(self):
        native = self._glm_native()
        parent = self.file.with_name("other.py")
        parent.write_bytes(GLM_REGISTRY.encode())
        native["parent_module"] = "sglang.srt.models.other"
        native["parent_source"] = source.SourceTree(self.root).describe_file(native["parent_module"])
        parent.write_bytes(GLM_REGISTRY.encode() + b"# changed\n")
        with self.assertWarnsRegex(RuntimeWarning, "other.py"):
            _, evidence = source.load_native(native)
        self.assertEqual(evidence["parent_source"]["match"], "compatible")

    def test_glm_registry_requires_registered_classes_and_matching_bases(self):
        native = self._glm_native()
        for suffix, before, after in (
            ("", "EntryClass =", "Removed ="),
            ("", "(DeepseekV2ForCausalLM)", "(OtherBase)"),
            ("", "models.deepseek_v2 import", "models.other import"),
            ("NextN", ", GlmMoeDsaForCausalLM,", ","),
            ("NextN", ", GlmMoeDsaForCausalLMNextN]", "]"),
            ("NextN", "class GlmMoeDsaForCausalLM(", "class Other("),
            ("NextN", "class GlmMoeDsaForCausalLMNextN(", "class Other("),
            ("NextN", "(DeepseekV3ForCausalLMNextN)", "(OtherBase)"),
        ):
            with self.subTest(suffix=suffix, change=before):
                native["params"]["architectures"] = ["GlmMoeDsaForCausalLM" + suffix]
                self.file.with_name("glm4_moe.py").write_bytes(GLM_REGISTRY.replace(before, after).encode())
                with self.assertRaises(NotImplementedError):
                    source.load_native(native)
                self.assertNotIn(native["module"], sys.modules)

    def test_different_package_already_loaded(self):
        source.bootstrap()
        import sglang
        with patch.object(sglang, "__file__", str(self.root / "different/sglang/__init__.py")):
            with self.assertRaisesRegex(NotImplementedError, "already imported"):
                source.load_native(self.native)
