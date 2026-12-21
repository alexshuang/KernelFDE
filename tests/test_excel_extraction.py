"""CPU-only acceptance test for static workbook cases in an extracted operator."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_sglang_bench_from_xlsx import HEADERS, write_workbook


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from inspect_shape_excel import build_cases, inspect_workbook, render_defaults
finally:
    sys.path.pop(0)


LIST_CASES = """
if __name__ == "__main__":
    import json
    import sys
    if "--list-cases" in sys.argv:
        print(json.dumps(CASES))
"""
MANUAL = """CUSTOM_CASES = {"manual": {"tokens": 8, "width": 128, "dtype": "BF16"}}
CASES = {**DEFAULT_CASES, **CUSTOM_CASES}
"""


def norm_report(path, tokens):
    write_workbook(path, {"prefill_shape": [
        ["输入 64 / 输出 16 / chunk " + str(tokens)], HEADERS,
        ["Prefill_Chunk", "norm", "rms_norm", "rms_norm",
         f"[[{tokens},128],[128]]", "[BF16,BF16]"],
    ]})
    return inspect_workbook(path, op_names=("rms_norm",))


def norm_params(row):
    tokens, width = row["input_shapes"][0]
    return {"tokens": tokens, "width": width, "dtype": row["input_dtypes"][0]}


class ExcelExtractionTests(unittest.TestCase):
    def test_custom_name_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            report = norm_report(Path(folder) / "A.xlsx", 64)
            with self.assertRaisesRegex(ValueError, "manual"):
                build_cases(report, norm_params, custom_names=("manual",), case_name=lambda _: "manual")

    def test_reextract_and_run_without_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bench = root / "bench_norm.py"
            tune = root / "tune_norm.py"
            patch = root / "bench_to_tune_norm.patch"
            bench.write_bytes(("DEFAULT_CASES = {}\n" + MANUAL + LIST_CASES).encode())
            tune.write_bytes(("from bench_norm import CASES\n" + LIST_CASES).encode())
            versions = []
            for workbook, tokens in (("A.xlsx", 64), ("B.xlsx", 32), ("B.xlsx", 32)):
                with tempfile.TemporaryDirectory() as inputs:
                    report = norm_report(Path(inputs) / workbook, tokens)
                    cases = build_cases(report, norm_params, custom_names=("manual",))
                    # The skill replaces only the generated table in the existing bench.
                    source = bench.read_text(encoding="utf-8")
                    retained = source[source.index("CUSTOM_CASES ="):]
                    bench.write_bytes((render_defaults(cases) + retained).encode())
                    versions.append(bench.read_bytes())

                listings = [
                    subprocess.check_output([sys.executable, "-BES", script.name, "--list-cases"], cwd=root)
                    for script in (bench, tune)
                ]
                self.assertEqual(listings[0], listings[1])
                listed = json.loads(listings[0])
                self.assertEqual(listed.pop("manual"), {"tokens": 8, "width": 128, "dtype": "BF16"})
                self.assertEqual(list(listed.values()), [{"tokens": tokens, "width": 128, "dtype": "BF16"}])
            self.assertNotEqual(versions[0], versions[1])
            self.assertEqual(versions[1], versions[2])

            subprocess.run(
                [sys.executable, "-B", str(SCRIPTS / "verify_extraction.py"), "--diff-only",
                 "--source", bench.name, "--extracted", tune.name, "--diff", patch.name],
                cwd=root, check=True, capture_output=True,
            )
            expected = tune.read_bytes()
            tune.write_bytes(bench.read_bytes())
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index", patch.name],
                           cwd=root, check=True, capture_output=True)
            self.assertEqual(tune.read_bytes(), expected)
