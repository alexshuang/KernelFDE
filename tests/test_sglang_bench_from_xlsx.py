import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "skills/sglang-bench-from-xlsx/scripts/generate_bench.py"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
HEADERS = ["stage", "module", "op_name", "op_type", "input_shapes", "input_dtypes"]
COMMON = "框架 sglang / 输入 4096 / 输出 1024 / prefix_cache 0 / memory_ratio 0.7 / s150"
GQA_DTYPES = "[BF16,FP8E4M3,FP8E4M3]"


def write_workbook(path, sheets):
    workbook = ET.Element("workbook")
    entries = ET.SubElement(workbook, "sheets")
    relationships = ET.Element("Relationships")
    with ZipFile(path, "w") as archive:
        for index, (name, rows) in enumerate(sheets.items(), start=1):
            relation = f"rId{index}"
            target = f"worksheets/sheet{index}.xml"
            ET.SubElement(entries, "sheet", {"name": name, f"{{{REL_NS}}}id": relation})
            ET.SubElement(relationships, "Relationship", Id=relation,
                          Type=f"{REL_NS}/worksheet", Target=target)
            sheet = ET.Element("worksheet")
            data = ET.SubElement(sheet, "sheetData")
            for row_number, values in enumerate(rows, start=1):
                row = ET.SubElement(data, "row", r=str(row_number))
                for column, value in enumerate(values):
                    if value:
                        cell = ET.SubElement(row, "c", r=f"{chr(65 + column)}{row_number}", t="inlineStr")
                        ET.SubElement(ET.SubElement(cell, "is"), "t").text = value
            archive.writestr(f"xl/{target}", ET.tostring(sheet))
        archive.writestr("xl/workbook.xml", ET.tostring(workbook))
        archive.writestr("xl/_rels/workbook.xml.rels", ET.tostring(relationships))


def sample_sheets(dtypes=GQA_DTYPES, decode_config="同一次调用 / bs64 / 不开投机"):
    model_labels = ["模型名称", "数据精度"]
    model = ["qwen3.5-35B-A3B", "FP8"]
    return {
        "预填充": [
            model_labels, model, [COMMON], ["这一次调用 / 1 卡 tp1 / chunk 6656"], HEADERS,
            ["Prefill_Chunk", "gqa", "gqa_attention", "mha",
             "[[1,16,6656,256],[1,2,4096,256],[1,2,4096,256]]", GQA_DTYPES],
            ["Prefill_Remainder", "gqa", "gqa_attention", "mha",
             "[[1,16,2560,256],[1,2,4096,256],[1,2,4096,256]]", GQA_DTYPES],
            ["Prefill_Remainder", "linear", "gdn_chunk_delta", "gdn_chunk_delta",
             "[[2560,16,128],[1,32,128,128]]", "[BF16,FP32]"],
            ["Prefill_Remainder", "setup", "create_scalar", "create", "[]", "[]"],
        ],
        "解码": [
            model_labels, model, [COMMON], [decode_config], HEADERS,
            ["", "gqa", "gqa_paged_attn", "mha",
             "[[64,16,1,256],[64,2,4608,256],[64,2,4608,256]]", dtypes],
        ],
    }


class SGLangBenchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workbook = self.root / "形状.xlsx"
        self.output = self.root / "scripts"

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(CLI), str(self.workbook), "--output-dir", str(self.output), *args],
            cwd=ROOT, capture_output=True, encoding="utf-8", check=False,
        )

    def test_extracts_attention_and_emits_one_script_per_stage(self):
        write_workbook(self.workbook, sample_sheets())
        result = self.run_cli("--inspect")
        self.assertEqual(result.returncode, 0, result.stderr)
        prefill, decode = json.loads(result.stdout)
        self.assertFalse(prefill["errors"] or decode["errors"])
        self.assertFalse(self.output.exists())
        self.assertEqual(prefill["parameters"]["batch_size"], 64)
        self.assertIsNone(prefill["settings"]["STEP_DEFAULT"])
        self.assertEqual(prefill["attention"][1]["inputs"][0]["shape"], [1, 16, 2560, 256])
        self.assertEqual(prefill["attention"][2]["inputs"][1],
                         {"name": "2", "shape": [1, 32, 128, 128], "dtype": "FP32"})
        self.assertEqual(decode["settings"]["STEP_DEFAULT"], 511)
        self.assertEqual(decode["parameters"]["scenario_label"], "s150")
        self.assertEqual(decode["attention"][0]["source"]["input_shapes"], "E6")
        self.assertEqual(decode["attention"][0]["inputs"][0]["dtype"], "BF16")
        self.assertEqual(decode["settings"]["KV_DTYPE_DEFAULT"], "fp8_e4m3")

        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({path.name for path in self.output.iterdir()}, {"预填充.sh", "解码.sh"})
        generated = (self.output / "解码.sh").read_bytes()
        self.assertIn(b"STEP_DEFAULT=511\n", generated)
        self.assertIn(b"PROFILE_PREFIX=sglang_decode\n", generated)
        self.assertNotIn(b"\r\n", generated)

    def test_generated_shell_scripts_pass_syntax_check(self):
        shell = shutil.which("sh")
        if os.name == "nt":
            git = shutil.which("git")
            shell = Path(git).parent.parent / "bin/sh.exe" if git else None
        if not shell or not Path(shell).is_file():
            self.skipTest("A POSIX shell is not available")

        write_workbook(self.workbook, sample_sheets())
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        for filename in ("预填充.sh", "解码.sh"):
            with self.subTest(script=filename):
                syntax = subprocess.run([str(shell), "-n", f"./{filename}"], cwd=self.output,
                                        capture_output=True, encoding="utf-8", check=False)
                self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_shape_dtype_count_mismatch_names_source_cells(self):
        write_workbook(self.workbook, sample_sheets("[BF16,FP8E4M3]"))
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("E6 / F6", result.stderr)
        self.assertIn("different lengths", result.stderr)
        self.assertFalse(self.output.exists())

    def test_reports_conflicting_metadata_and_invalid_decode_step(self):
        write_workbook(self.workbook, sample_sheets(decode_config="同一次调用 / bs64 / 输入 2048"))
        conflict = self.run_cli()
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("解码!A3, 解码!A4", conflict.stderr)
        self.assertIn("--input-len", conflict.stderr)

        invalid_step = self.run_cli("--input-len", "4096", "--profile-start-step", "1023")
        self.assertEqual(invalid_step.returncode, 2)
        self.assertIn("1023", invalid_step.stderr)
        self.assertFalse(self.output.exists())

        valid_step = self.run_cli("--input-len", "4096", "--profile-start-step", "150")
        self.assertEqual(valid_step.returncode, 0, valid_step.stderr)
        self.assertIn("4247", (self.output / "解码.sh").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
