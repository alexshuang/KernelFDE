"""Exercise a generated profiling package with CPU substitutes for the GPU tools."""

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
device = dict(arch="gfx938", compute_units=72, index=1, name="replay device", warp_size=64)
workspace.finish(root, token, {"device": device}, tuning_mode="tuned")
"""

TORCH = """
from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace

Path(os.environ["GPU_IMPORT"]).touch()
__version__ = "2.11.0"
version = SimpleNamespace(hip="stub")
class Tensor: pass

class CUDA:
    index = 0

    def is_available(self): return True
    def synchronize(self): pass
    def current_device(self): return self.index

    @contextmanager
    def device(self, index):
        old, self.index = self.index, index
        try:
            yield
        finally:
            self.index = old

    def get_device_properties(self, index):
        assert index == 1
        return SimpleNamespace(multi_processor_count=72, name="different device alias")

cuda = CUDA()
"""

TRITON = """
from types import SimpleNamespace
__version__ = "3.6.0"
target = SimpleNamespace(arch="gfx938", warp_size=64, backend="hip")
runtime = SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: target)))
"""

PEAK_STUB = """
import os
import torch

def record(kind):
    assert os.environ["A"] == "B"
    assert torch.cuda.current_device() == 1
    with open(os.environ["PEAK_CALLS"], "a") as calls:
        print(kind, file=calls)
"""

HBM = PEAK_STUB + """
def measure(kind):
    record(kind)
    rate = {"hbm_read": 1000, "hbm_write": 800}[kind]
    return dict(bandwidth_gb_s=rate, duration_ms=1.0, payload_bytes_per_pass=rate * 10**6)
"""

COMPUTE = PEAK_STUB + """
class UnsupportedError(RuntimeError): pass

def measure(kind):
    record(kind)
    if kind == "fp8_matmul":
        raise UnsupportedError("FP8 matrix operations unavailable")
    rate = {"bf16_matmul": 150, "fp16_matmul": 120, "fp32_vector": 18}[kind]
    return dict(tflops=rate, duration_ms=1.0, flops_per_pass=rate * 10**9)
"""


class ProfileCaseIntegrationTests(unittest.TestCase):
    def check_peaks(self, work):
        output = work / "output"
        run = json.loads((output / "profile-run.json").read_bytes())
        data = (output / "hardware-peaks.json").read_bytes()
        report = json.loads(data)
        self.assertEqual(report["hardware_id"], "gfx938_cu72")
        self.assertEqual(report["measurement_environment"]["device"]["name"], "different device alias")
        self.assertEqual(report["measurement_environment"]["runtime"]["hip"], "stub")
        self.assertEqual(report["run_id"], run["run_id"])
        self.assertEqual(report["build_id"], run["build_id"])
        metrics = report["metrics"]
        self.assertEqual(metrics["fp8_matmul"]["status"], "unsupported")
        for kind, rate in (("hbm_read", 1000), ("hbm_write", 800), ("bf16_matmul", 150),
                           ("fp16_matmul", 120), ("fp32_vector", 18)):
            with self.subTest(kind=kind):
                metric = metrics[kind]
                self.assertEqual(metric["status"], "ok")
                self.assertEqual(metric["duration_ms"], 1.0)
                if kind.startswith("hbm"):
                    self.assertEqual(metric["bandwidth_gb_s"], rate)
                    self.assertEqual(metric["payload_bytes_per_pass"], rate * 10**6)
                else:
                    self.assertEqual(metric["tflops"], rate)
                    self.assertEqual(metric["flops_per_pass"], rate * 10**9)
        return data

    def test_excel_and_later_custom_cases_are_captured_in_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            package, tools, profiles = root / "package", root / "stubs", root / "profiles"
            templates = package / "profiling_templates"
            templates.mkdir(parents=True)
            tools.mkdir()
            (templates / "collect_profile_artifacts.py").touch()
            # A newly installed builder must be able to consume an older extraction.
            export = "kernel/kernel-device=gfx938_cu72.json"
            legacy = package / "config" / export
            legacy.parent.mkdir(parents=True)
            winner = b'{"config":{"(1,)":{"num_warps":4}}}\n'
            legacy.write_bytes(winner)
            loader = f"""
import json
from pathlib import Path
_CONFIG_DIR = Path(__file__).resolve().parent / "config"
options = json.loads((_CONFIG_DIR / "{export}").read_bytes())["config"]["(1,)"]
"""
            (package / "demo.py").write_text(loader)
            (package / "requirements.txt").write_text("tritonx\n")
            bench = package / "bench_demo.py"
            bench.write_text(BENCH)
            (package / "tune_demo.py").write_text("""
import os
from demo import options
assert options["num_warps"] == 4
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
                            "--runtime", f"config/{export}",
                            "--case-source", "excel", "--env", "A=B"], check=True)

            bench.write_text(BENCH.replace("CUSTOM_CASES = {}",
                                          'CUSTOM_CASES = {"manual": {"pages": 16}, "bad": {"pages": 0}}'))
            (tools / "tritonx.py").write_text(TRITONX)
            (tools / "torch.py").write_text(TORCH)
            (tools / "triton.py").write_text(TRITON)
            # Exercise the packaged controller, replacing only the device microbenchmarks.
            for name in ("hardware_peaks.py", "hbm_peaks.py", "compute_peaks.py"):
                self.assertTrue((templates / name).is_file(), name)
            (templates / "hbm_peaks.py").write_text(HBM)
            (templates / "compute_peaks.py").write_text(COMPUTE)
            (tools / "original").touch()
            python = shlex.quote(Path(sys.executable).as_posix())
            (templates / "prof.sh").write_bytes(f"{python} -B - <<'PY'\n{PROFILE}\nPY\n".encode())
            calls = root / "calls"
            gpu_import = root / "gpu-import"
            peak_calls = root / "peak-calls"
            env = dict(os.environ, PYTHONPATH=str(tools), CALLS=str(calls), TRITON_CACHE_DIR=str(tools),
                       GPU_IMPORT=str(gpu_import), PEAK_CALLS=str(peak_calls), A="override via --env",
                       TRITON_DUMP_DIR=str(original.parents[1]))
            if os.name == "nt":
                env["PATH"] = str(Path(shutil.which("git")).parents[1] / "bin") + os.pathsep + env["PATH"]

            listed = subprocess.run([sys.executable, "-B", str(package / "prof_demo.py"), "--list-cases"],
                                    cwd=root, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(listed.stdout.splitlines(), ["excel", "manual", "bad"])
            self.assertFalse(gpu_import.exists())
            self.assertFalse(peak_calls.exists())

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
                required = {f["path"]: f["role"] for f in manifest["required_files"]}
                self.assertIn("profile-case.json", required)
                self.assertEqual(required[f"configs/{export}"], "runtime")
                self.assertFalse((work / "config").exists())
                self.assertEqual((work / "configs" / export).read_bytes(), winner)
                self.assertEqual((work / "demo.py").read_text(), loader.replace('/ "config"', '/ "configs"'))
                self.assertFalse((work / "capture-only.txt").exists())
                self.assertEqual(manifest["pt_path"], pt)
                self.assertEqual(manifest["operator"], "demo.op")
                record = json.loads((work / "profile-case.json").read_bytes())
                self.assertEqual((record["name"], record["source"]), (case, source))
                self.assertEqual(record["pt_sha256"], manifest["pt_sha256"])
                self.assertTrue((work / ".git/HEAD").is_file())
                peaks = self.check_peaks(work)
                archive, = work.glob("output_*.tar.gz")
                with tarfile.open(archive) as tar:
                    self.assertIn("output/profile-run.json", tar.getnames())
                    self.assertEqual(tar.extractfile("output/hardware-peaks.json").read(), peaks)
                with zipfile.ZipFile(work.with_suffix(".zip")) as bundle:
                    self.assertTrue(any(name.endswith(pt) for name in bundle.namelist()))
                    self.assertEqual(bundle.read(f"{work.name}/configs/{export}"), winner)
                    self.assertNotIn(f"{work.name}/config/{export}", bundle.namelist())
                    self.assertEqual(bundle.read(f"{work.name}/output/hardware-peaks.json"), peaks)

            self.assertEqual((package / "demo.py").read_text(), loader)
            self.assertFalse((package / "configs").exists())
            self.assertEqual(legacy.read_bytes(), winner)
            failed = profile("bad")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("invalid token count", failed.stderr)
            self.assertFalse((profiles / "op-000000000000.zip").exists())
            self.assertEqual(calls.read_text().splitlines(), ["16", "16", "32", "32", "0"])
            self.assertEqual(peak_calls.read_text().splitlines(), [
                "hbm_read", "hbm_write", "bf16_matmul", "fp16_matmul", "fp8_matmul", "fp32_vector",
            ] * 2)
            self.assertEqual(list(original.parent.iterdir()), [original])
            self.assertEqual(original.read_bytes(), b"recorded PT")
