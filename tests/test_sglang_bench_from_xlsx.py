import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "skills/sglang-bench-from-xlsx/scripts/generate_bench.py"
read_workbook = runpy.run_path(str(CLI.with_name("read_workbook.py")))["read_workbook"]
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
HEADERS = ["stage", "module", "op_name", "op_type", "input_shapes", "input_dtypes"]
COMMON = "框架 sglang / 输入 4096 / 输出 1024 / prefix_cache 0 / memory_ratio 0.7 / s150"
GQA_DTYPES = "[BF16,FP8E4M3,FP8E4M3]"


def write_workbook(path, sheets, *, merges=()):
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
                        if isinstance(value, int):  # Deliberately invalid shared-string reference.
                            cell.set("t", "s")
                            ET.SubElement(cell, "v").text = str(value)
                        else:
                            ET.SubElement(ET.SubElement(cell, "is"), "t").text = value
            if merges:
                merged = ET.SubElement(sheet, "mergeCells")
                for ref in merges:
                    ET.SubElement(merged, "mergeCell", ref=ref)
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
        self.enterContext(patch.dict(os.environ, PYTHONIOENCODING="utf-8"))
        for key in ("SGLANG_ROOT", "DUMP_INPUTS", "PAGE_SIZE"):
            os.environ.pop(key, None)
        self.project = self.root / "project"
        package = self.project / "python/sglang"
        self.model = package / "srt/models/qwen3_5.py"
        self.model.parent.mkdir(parents=True)
        (package / "__init__.py").write_text("raise RuntimeError('host imported SGLang')\n",
                                             encoding="utf-8")
        self.model.write_text(
            "class Qwen3_5AttentionDecoderLayer:\n"
            "    def forward(self, positions, hidden_states, residual, forward_batch,\n"
            "                captured_last_layer_outputs=None, **kwargs):\n"
            "        raise RuntimeError('host ran a model')\n",
            encoding="utf-8")

    def run_cli(self, *args, workbook=None, with_root=True):
        project = ["--sglang-root", str(self.project)] if with_root else []
        return subprocess.run(
            [sys.executable, str(CLI), str(workbook or self.workbook),
             "--output-dir", str(self.output), *project, *args],
            cwd=ROOT, capture_output=True, encoding="utf-8", check=False,
        )

    def test_optional_row_details_keep_merged_step_source_and_raw_columns(self):
        row = ["Prefill_Chunk", "moe", "gate_up", "gemm", "[[4,8]]", "[FP4E2M1]"]
        for label in ("step", "Step ID", "chunk_step", "chunk-index", "decode_step"):
            with self.subTest(label=label):
                write_workbook(self.workbook, {"ops": [
                    [*HEADERS, label, "output_shapes", "act_quant (group)"],
                    [*row, "0", "[[4,16]]", " fp4 g32 "],
                    [*row, "", "[[4,16]]", ""],
                    [*row, "003"],
                ]}, merges=["G2:G3"])
                plain = read_workbook(self.workbook)[0]["operators"]
                detailed = read_workbook(self.workbook, include_details=True)[0]["operators"]
                self.assertEqual([(op["step"], op["step_cell"]) for op in detailed],
                                 [("0", "G2"), ("0", "G2"), ("003", "G4")])
                self.assertEqual(detailed[0]["details"], {
                    "H": {"header": "output_shapes", "value": "[[4,16]]"},
                    "I": {"header": "act_quant (group)", "value": " fp4 g32 "},
                })
                self.assertNotIn("I", detailed[1]["details"])
                self.assertEqual(plain, [{k: v for k, v in op.items() if k not in {"step", "step_cell", "details"}}
                                         for op in detailed])

    def test_optional_row_errors_are_local_to_malformed_or_ambiguous_rows(self):
        row = ["Decode", "moe", "gate", "linear", "[[4,8]]", "[BF16]"]
        write_workbook(self.workbook, {"ops": [
            [*HEADERS, "step", "decode_step"],
            [*row, "0", "1"],
            [*row[:4], "bad shape", "[BF16]"],
            [*row, "", "7"],
        ]})
        plain = read_workbook(self.workbook)[0]
        self.assertEqual(len(plain["errors"]), 1)
        self.assertFalse(any("errors" in op for op in plain["operators"]))
        sheet = read_workbook(self.workbook, include_details=True)[0]
        conflict, malformed, valid = sheet["operators"]
        self.assertIn("G2, H2", conflict["errors"][0])
        self.assertNotIn("step", conflict)
        self.assertEqual(malformed["errors"], plain["errors"])
        self.assertEqual(sheet["errors"], conflict["errors"] + malformed["errors"])
        self.assertFalse(valid.get("errors"))
        self.assertEqual((valid["step"], valid["step_cell"]), ("7", "H4"))

    def test_operator_filter_precedes_input_and_detail_decoding(self):
        write_workbook(self.workbook, {"ops": [
            [*HEADERS, "step", "quant"],
            [" Decode ", " layer ", "moe", "gemm", 999, "[FP4]", "7", 998],
            ["", "", " attn ", " mha ", "[[16,128]]", "[BF16]", "0", "off"],
        ]}, merges=["A2:A3", "B2:B3"])
        self.assertTrue(any("shared string index 999" in error
                            for error in read_workbook(self.workbook)[0]["errors"]))
        module = read_workbook.__globals__
        shapes = Mock(wraps=module["_parse_shapes"])
        labels = Mock(wraps=module["_parse_labels"])
        values = Mock(wraps=module["_cell_value"])
        selected = Mock(side_effect=lambda identity: identity["op_name"] == "attn")
        with patch.dict(module, _parse_shapes=shapes, _parse_labels=labels, _cell_value=values):
            names = read_workbook(self.workbook, include_details=True, names_only=True)[0]
            self.assertFalse(names["errors"])
            self.assertEqual(names["operators"][1], {
                "sheet": "ops", "row": 3, "stage": "Decode", "module": "layer",
                "op_name": "attn", "op_type": "mha",
            })
            shapes.assert_not_called()
            labels.assert_not_called()
            self.assertFalse({"E2", "F2", "G2", "H2", "E3", "F3", "G3", "H3"} &
                             {call.args[0].get("r") for call in values.call_args_list})
            values.reset_mock()
            result = read_workbook(self.workbook, include_details=True, operator_filter=selected)[0]
            self.assertEqual([call.args[0] for call in selected.call_args_list], names["operators"])
            self.assertFalse(result["errors"])
            self.assertEqual([op["row"] for op in result["operators"]], [3])
            shapes.assert_called_once_with("[[16,128]]")
            labels.assert_called_once_with("[BF16]", "input_dtypes")
            self.assertFalse({"E2", "F2", "G2", "H2"} &
                             {call.args[0].get("r") for call in values.call_args_list})

    def test_directory_host_and_generated_entry(self):
        from test_sglang_module_workbook import short
        write_workbook(self.workbook, short())
        (self.root / "~$lock.xlsx").write_bytes(b"not a workbook")
        made = self.run_cli("--capture-attention", workbook=self.root)
        self.assertEqual(made.returncode, 0, made.stderr)
        dest = self.output / self.workbook.stem
        self.assertEqual(sorted(p.name for p in dest.glob("*.sh")),
                         ["decode_shape.sh", "prefill_shape.sh"])
        self.assertTrue((dest / "module_models/entry.py").exists())
        self.assertFalse((dest / "bench_one_batch_runner.py").exists())
        native = json.loads((dest / "decode_shape.json").read_bytes())["cases"][0]["native"]
        self.assertEqual(native["class_name"], "Qwen3_5AttentionDecoderLayer")
        self.assertEqual(native["source"]["path"], "python/sglang/srt/models/qwen3_5.py")
        self.assertEqual(native["source"]["forward_line"], 2)
        cmd = [sys.executable, str(dest / "module_runner.py"), str(dest / "decode_shape.json")]
        for options, backend in [([], "triton"), (["fa3"], "fa3"), (["--attention-backend", "fa3"], "fa3")]:
            data = json.loads(subprocess.check_output(cmd + options + ["--dry-run"], cwd=self.root))
            self.assertEqual(data["backend"], backend)
            case = data["groups"][0]["cases"][0]
            self.assertEqual(case["max_queries"], 64)
            self.assertIn("decode_attention_fwd" if backend == "triton" else "flash_attn_with_kvcache",
                          case["targets_to_capture"])
        for flags in [["fa2"], ["fa3", "--attention-backend", "triton"], ["--row", "999"],
                      ["--profile", "--profile-start-step", "1024"]]:
            r = subprocess.run(cmd + flags + ["--dry-run"], capture_output=True)
            self.assertNotEqual(r.returncode, 0, flags)

    def test_dsa_options_are_read_from_source_without_import(self):
        with patch.object(sys, "path", [str(CLI.parents[1] / "assets"), *sys.path]):
            from module_models.glm_dsa import dsa_choices as read_choices
        tree = Mock()
        tree.read_file.return_value = b"""
raise RuntimeError("must not import")
class Options:
    dsa_prefill_backend: A[str, Arg(choices=["p", "both"])] = None
    dsa_decode_backend: A[str, Arg(choices=["d", "both"])] = None
"""
        self.assertEqual(read_choices(tree), dict(dsa_prefill_backend=["p", "both"],
                                                   dsa_decode_backend=["d", "both"]))
        tree.read_file.side_effect = [ValueError("legacy layout"), b"""
DSA_CHOICES = ["legacy"]
class ServerArgs:
    dsa_prefill_backend: A[str, Arg(choices=DSA_CHOICES)] = None
    dsa_decode_backend: A[str, Arg(choices=DSA_CHOICES)] = None
"""]
        self.assertEqual(read_choices(tree), dict(dsa_prefill_backend=["legacy"],
                                                   dsa_decode_backend=["legacy"]))

    def test_generation_and_revision_selection_need_a_project(self):
        from test_sglang_module_workbook import short
        write_workbook(self.workbook, short())
        for args in ([], ["--inspect", "--sglang-ref", "HEAD"]):
            with self.subTest(args=args):
                result = self.run_cli(*args, with_root=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--sglang-root", result.stderr)
                self.assertFalse(self.output.exists())

    def test_unavailable_native_layer_is_skipped(self):
        from test_sglang_module_workbook import short
        write_workbook(self.workbook, short())
        self.model.write_text("class DifferentLayer: pass\n", encoding="utf-8")
        made = self.run_cli("--capture-attention")
        self.assertEqual(made.returncode, 0, made.stderr)
        cmd = [sys.executable, str(self.output / "module_runner.py"),
               str(self.output / "decode_shape.json"), "--dry-run"]
        for flags in ([], ["fa3"]):
            data = json.loads(subprocess.check_output(cmd + flags, cwd=self.root))
            self.assertEqual(data["initialization_count"], 0)
            case = data["groups"][0]["cases"][0]
            self.assertIn("Qwen3_5AttentionDecoderLayer", case["unsupported_reason"])
            self.assertEqual(case["forwards"], 0)
            self.assertEqual(case["targets_to_capture"], [])
        # A worksheet with no supported modules must finish without importing
        # Torch, TritonX, or the user's model package.
        completed = subprocess.run(cmd[:-1] + ["--profile"], cwd=self.root, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result, = (self.output / "results").glob("*/result.json")
        summary = json.loads(result.read_bytes())
        self.assertEqual(summary["counts"]["UNSUPPORTED"], 1)
        self.assertEqual(summary["counts"]["EXECUTED"], 0)
        self.assertEqual(summary["cases"][0]["forward"], "NOT_RUN")
        self.assertFalse((result.parent / "forwards.jsonl").exists())
        self.assertFalse((self.output / "tritonx_dump").exists())
        self.assertFalse((self.output / "profiles").exists())

    def test_skip_is_local_to_module(self):
        from test_sglang_module_workbook import short
        sheets = short()
        decode = sheets["decode_shape"]
        blocked = [[stage, "unmapped_layer", *cols] for stage, _, *cols in decode[3:]]
        decode[3:3] = blocked
        write_workbook(self.workbook, sheets)
        made = self.run_cli("--capture-attention")
        self.assertEqual(made.returncode, 0, made.stderr)
        cmd = [sys.executable, str(self.output / "module_runner.py"),
               str(self.output / "decode_shape.json"), "fa3", "--dry-run"]
        data = json.loads(subprocess.check_output(cmd, cwd=self.root))
        self.assertEqual(data["initialization_count"], 1)
        skipped, active = (g["cases"][0] for g in data["groups"])
        self.assertTrue(skipped["unsupported_reason"])
        self.assertEqual(skipped["targets_to_capture"], [])
        self.assertEqual(active["native"]["class_name"], "Qwen3_5AttentionDecoderLayer")
        self.assertTrue(active["targets_to_capture"])
        self.assertEqual(active["forwards"], 1)
        self.assertTrue(data["dump"])
        self.assertTrue(data["profile"])
        self.assertEqual(data["repeat"], 5)

    def test_dump_is_opt_in_and_not_shell_content(self):
        from test_sglang_module_workbook import short
        sheets = short()
        sheets["decode_shape"][-1][1] = "$(touch SHOULD_NOT_EXIST)"
        write_workbook(self.workbook, sheets)
        for flags, expected in [([], 0), (["--dump-target", "decode@triton=example.x:fn,power_of_2"], 1)]:
            r = self.run_cli(*flags)
            self.assertEqual(r.returncode, 0, r.stderr)
            cfg = json.loads((self.output / "decode_shape.json").read_bytes())
            self.assertFalse(cfg["capture_attention"])
            self.assertEqual(len(cfg["dump_targets"]), expected)
            script = (self.output / "decode_shape.sh").read_bytes()
            self.assertNotIn(b"touch", script)
            self.assertNotIn(b"\r", script)
        self.assertNotEqual(self.run_cli("--dump-target", "decode=bad;touch:fn").returncode, 0)

    def test_inspect_without_writes_and_filename_collision(self):
        from test_sglang_module_workbook import short
        workbook = short()
        write_workbook(self.workbook, workbook)
        result = self.run_cli("--inspect", with_root=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)[1]["cases"][0]["shape_cell"], "E5")
        self.assertFalse(self.output.exists())
        workbook["decode shape"] = workbook["decode_shape"]
        write_workbook(self.workbook, workbook)
        self.assertNotEqual(self.run_cli().returncode, 0)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
