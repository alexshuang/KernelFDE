"""Exercise the extraction-side builder and case selection without GPU libraries."""

import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import profile_cases as prof
    import render_profiling as render


BENCH = """
from dataclasses import asdict, dataclass
import json, sys

@dataclass
class Case:
    batch: int

DEFAULT_CASES = {"small": Case(1), "mid": Case(8), "large": Case(32)}
CUSTOM_CASES = {"user": Case(16)}
CASES = {**DEFAULT_CASES, **CUSTOM_CASES}
if __name__ == "__main__" and "--list-cases" in sys.argv and "--json" in sys.argv:
    print(json.dumps({"cases": CASES, "defaults": list(DEFAULT_CASES)}, default=asdict))
    raise SystemExit

raise AssertionError("GPU code must not run while listing cases or copying recorded PTs")
"""


class ProfileBuilderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.package = self.root / "package"
        self.templates = self.package / "profiling_templates"
        self.templates.mkdir(parents=True)
        (self.templates / render.COLLECTOR).touch()
        for name in ("demo.py", "tune_demo.py", "requirements.txt", "util.py"):
            (self.package / name).touch()
        self.bench = self.package / "bench_demo.py"
        self.bench.write_text(BENCH)
        self.report = self.package / "input_shapes.json"
        self.options = dict(stem="demo", operator="model.demo.op", entry="op", code=["util.py"])

    def bindings(self):
        inputs = self.package / "dump_dir" / "inputs"
        inputs.mkdir(parents=True)
        records = []
        for name, batch in (("small", 1), ("mid", 8), ("large", 32)):
            path = inputs / f"op-{batch:012x}.pt"
            with zipfile.ZipFile(path, "w") as archive:
                data = {"func_name": "op", "inputs": {"batch": batch}}
                archive.writestr("test/data.pkl", pickle.dumps(data))
            records.append({"name": f"step_{batch}", "bench_name": name, "source": path.name})
        self.report.write_text(json.dumps({"function": "op", "selected_cases": records}))
        return inputs

    def install(self, source, **kw):
        render.install_builder(self.package, **self.options, case_source=source, **kw)
        return json.loads((self.templates / "builder.json").read_bytes())

    def invoke(self, *args):
        return subprocess.run([sys.executable, "-B", str(self.package / "prof_demo.py"), *args],
                              cwd=self.root, capture_output=True, text=True)

    def test_cli_requires_one_live_case_or_list(self):
        config = self.install("synthetic")
        self.assertEqual(config["bindings"], {})
        self.assertIn("util.py", config["code"])
        self.assertTrue((self.templates / "capture_case.py").is_file())
        self.assertEqual(self.invoke("--list-cases").stdout.splitlines(), ["small", "mid", "large", "user"])
        for args in ((), ("--case", "missing"), ("--case", "mid", "large"),
                     ("--case", "mid", "--case", "mid"), ("--case", "mid", "--list-cases"), ("-p", "12")):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args).returncode, 2)
        self.assertFalse((self.root / "profiling_dir").exists())
        with patch.object(prof, "_capture") as capture:
            for name in ("small", "mid", "large", "user"):
                prof._prepare_input(self.root, config, name, {}, name != "user")
                capture.assert_called_with(self.root, config, name)

    def test_pt_copy_uses_final_name_and_does_not_recapture(self):
        inputs = self.bindings()
        config = self.install("pt")
        work = self.root / "work"
        work.mkdir()
        source = inputs / "op-000000000008.pt"
        original = source.read_bytes()
        with patch.object(prof, "ROOT", self.package), patch.object(prof, "_capture") as capture:
            copied = prof._prepare_input(work, config, "mid", {"batch": 8}, True)
            self.assertEqual(copied.name, source.name)
            self.assertEqual(copied.read_bytes(), original)
            self.assertEqual(list((work / "inputs").iterdir()), [copied])
            capture.assert_not_called()
            prof._prepare_input(work, config, "user", {"batch": 16}, False)
            capture.assert_called_once_with(work, config, "user")
        source.write_bytes(b"changed")
        self.assertIn("Original PT changed", self.invoke("--case", "mid").stderr)
        source.unlink()
        self.assertIn(source.name, self.invoke("--case", "mid").stderr)
        self.bench.write_text(BENCH.replace("Case(8)", "Case(9)"))
        self.assertIn("PT-bound case", self.invoke("--case", "mid").stderr)
        self.assertEqual(copied.read_bytes(), original)
        self.assertFalse(list((self.root / "profiling_dir").iterdir()))

    def test_preserves_current_config_paths_and_rejects_mixed_inputs(self):
        name = "kernel-device=gfx938_cu72.json"
        config_path = f"configs/{name}"
        (self.package / "configs").mkdir()
        (self.package / config_path).write_bytes(b'{"config": {}}')
        code = b'_CONFIG_DIR = Path(__file__).resolve().parent / "configs"\n'
        (self.package / "demo.py").write_bytes(code)
        config = self.install("synthetic", runtime=[config_path])
        work = self.root / "work"
        with patch.object(prof, "ROOT", self.package), patch.object(prof, "TEMPLATES", self.templates):
            self.assertEqual(prof._copy_files(work, config), config)
            self.assertEqual((work / "demo.py").read_bytes(), code)
            self.assertEqual((work / config_path).read_bytes(), b'{"config": {}}')
        (self.package / "config").mkdir()
        (self.package / "config" / name).touch()
        with self.assertRaisesRegex(ValueError, "Conflicting configuration directories"):
            self.install("synthetic", replace=True, runtime=[config_path, f"config/{name}"])

    def test_reject_ambiguous_or_incomplete_bindings_and_sealed_updates(self):
        self.bindings()
        records = json.loads(self.report.read_bytes())["selected_cases"]
        for group in (records[:1], records * 2, [dict(record, source=records[0]["source"]) for record in records],
                      [dict(records[0], source="../op-a.pt")]):
            with self.subTest(group=group):
                self.report.write_text(json.dumps({"selected_cases": group}))
                with self.assertRaises(ValueError):
                    self.install("pt")
        self.assertFalse((self.package / "prof_demo.py").exists())
        (self.package / "profile-manifest.json").touch()
        with self.assertRaisesRegex(ValueError, "unsealed"):
            self.install("excel", replace=True)

    def test_switch_to_excel_clears_old_binding_without_changing_replay(self):
        self.bindings()
        report = self.report.read_bytes()
        self.install("pt")
        with self.assertRaises(FileExistsError):
            self.install("excel")
        config = self.install("excel", replace=True)
        self.assertFalse(config["bindings"])
        self.assertEqual(self.report.read_bytes(), report)
        with patch.object(prof, "_capture") as capture:
            prof._prepare_input(self.root, config, "mid", {"batch": 8}, True)
            capture.assert_called_once_with(self.root, config, "mid")
