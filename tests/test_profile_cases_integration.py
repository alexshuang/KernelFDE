"""Exercise a generated profiling package with CPU substitutes for TritonX and xprof."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile


RENDER = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts/render_profiling.py"

BENCH = """
import json, sys
DEFAULT_CASES = {"excel": {"pages": 8}}
CUSTOM_CASES = {}
CASES = {**DEFAULT_CASES, **CUSTOM_CASES}
if __name__ == "__main__" and "--list-cases" in sys.argv:
    print(json.dumps({"cases": CASES, "defaults": list(DEFAULT_CASES)}))
    raise SystemExit

def make_inputs(spec):
    return {"tokens": 2 * spec["pages"]}
"""

TRITONX = """
import os, pickle, zipfile
from pathlib import Path
from types import SimpleNamespace
from inspect_kernel_inputs import read_pt

inputs = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs"
assert os.environ["A"] == "B"

def dump_inputs(target, *, compress_all):
    assert target.__module__ == "tune_demo" and target.__name__ == "op"
    assert not Path(os.environ["TRITON_CACHE_DIR"]).joinpath("original").exists()
    def wrapped(**kwargs):
        inputs.mkdir(exist_ok=True, parents=True)
        Path("capture-only.txt").touch()
        pt = inputs / ("op-%012x.pt" % kwargs["tokens"])
        with zipfile.ZipFile(pt, "w") as z:
            z.writestr("archive/data.pkl", pickle.dumps({"func_name": "op", "inputs": kwargs}))
        return target(**kwargs)  # Like TritonX, write first, then launch the operator.
    return wrapped

def replay_inputs(target):
    def replay_all():
        pt, = inputs.glob("*.pt")
        name, kwargs, _ = read_pt(pt)
        assert name == target.__name__
        target(**kwargs)
    return SimpleNamespace(replay_all=replay_all)
"""

PROFILE = """
from pathlib import Path
import profile_workspace as workspace
root = Path.cwd()
token = workspace.begin(root)
(root / "output").mkdir()
(root / "perf_out").mkdir()
workspace.finish(root, token, {}, tuning_mode="tuned")
"""


class ProfileCaseIntegrationTests(unittest.TestCase):
    def test_excel_and_later_custom_cases_are_captured_in_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            package, tools, profiles = root / "package", root / "stubs", root / "profiles"
            templates = package / "profiling_templates"
            templates.mkdir(parents=True)
            tools.mkdir()
            (templates / "collect_profile_artifacts.py").touch()
            (package / "demo.py").touch()
            (package / "requirements.txt").write_text("tritonx\n")
            bench = package / "bench_demo.py"
            bench.write_text(BENCH)
            (package / "tune_demo.py").write_text("""
import os
def op(tokens):
    with open(os.environ["CALLS"], "a") as calls:
        print(tokens, file=calls)
    if not tokens:
        raise RuntimeError("invalid token count")
""")
            # The recorded input has the exact filename the Excel capture will use.
            original = package / "dump_dir/inputs/op-000000000010.pt"
            original.parent.mkdir(parents=True)
            original.write_bytes(b"recorded PT")
            subprocess.run([sys.executable, "-B", str(RENDER), "builder", str(package),
                            "--stem", "demo", "--entry", "op", "--operator", "demo.op",
                            "--case-source", "excel", "--env", "A=B"], check=True)

            bench.write_text(BENCH.replace("CUSTOM_CASES = {}",
                                          'CUSTOM_CASES = {"manual": {"pages": 16}, "bad": {"pages": 0}}'))
            (tools / "tritonx.py").write_text(TRITONX)
            (tools / "torch.py").write_text("from types import SimpleNamespace\nclass Tensor: pass\n"
                                            "cuda = SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)\n")
            (tools / "original").touch()
            python = shlex.quote(Path(sys.executable).as_posix())
            (templates / "prof.sh").write_bytes(f"{python} -B - <<'PY'\n{PROFILE}\nPY\n".encode())
            calls = root / "calls"
            env = dict(os.environ, PYTHONPATH=str(tools), CALLS=str(calls), TRITON_CACHE_DIR=str(tools),
                       TRITON_DUMP_DIR=str(original.parents[1]))
            if os.name == "nt":
                env["PATH"] = str(Path(shutil.which("git")).parents[1] / "bin") + os.pathsep + env["PATH"]

            def profile(case):
                return subprocess.run([sys.executable, "-B", str(package / "prof_demo.py"), "--case", case,
                                       "-o", str(profiles)], cwd=root, env=env, capture_output=True, text=True)

            for case, source, tokens in (("excel", "excel", 16), ("manual", "custom", 32)):
                result = profile(case)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                work = profiles / f"op-{tokens:012x}"
                pt = f"inputs/{work.name}.pt"
                self.assertEqual(list((work / "inputs").iterdir()), [work / pt])
                manifest = json.loads((work / "profile-manifest.json").read_bytes())
                self.assertIn("profile-case.json", {f["path"] for f in manifest["required_files"]})
                self.assertFalse((work / "capture-only.txt").exists())
                self.assertEqual(manifest["pt_path"], pt)
                self.assertEqual(manifest["operator"], "demo.op")
                record = json.loads((work / "profile-case.json").read_bytes())
                self.assertEqual((record["name"], record["source"]), (case, source))
                self.assertEqual(record["pt_sha256"], manifest["pt_sha256"])
                self.assertTrue((work / ".git/HEAD").is_file())
                archive, = work.glob("output_*.tar.gz")
                with tarfile.open(archive) as tar:
                    self.assertIn("output/profile-run.json", tar.getnames())
                with zipfile.ZipFile(work.with_suffix(".zip")) as bundle:
                    self.assertTrue(any(name.endswith(pt) for name in bundle.namelist()))

            failed = profile("bad")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("invalid token count", failed.stderr)
            self.assertFalse((profiles / "op-000000000000.zip").exists())
            self.assertEqual(calls.read_text().splitlines(), ["16", "16", "32", "32", "0"])
            self.assertEqual(list(original.parent.iterdir()), [original])
            self.assertEqual(original.read_bytes(), b"recorded PT")
