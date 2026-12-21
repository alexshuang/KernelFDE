import json
import os
import runpy
import shutil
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
SUPPORT_FILES = {"bench_one_batch_runner.py", "chunked_prefill.py", "capture_decode.py"}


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

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(CLI), str(self.workbook), "--output-dir", str(self.output), *args],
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
        setup_op = prefill["operators"][-1]
        self.assertEqual(setup_op["op_name"], "create_scalar")
        self.assertEqual(setup_op["input_shapes"], [])
        self.assertEqual(setup_op["input_dtypes"], [])
        self.assertEqual((setup_op["shape_cell"], setup_op["dtype_cell"]), ("E9", "F9"))
        self.assertEqual(decode["settings"]["STEP_DEFAULT"], 511)
        self.assertEqual(decode["parameters"]["scenario_label"], "s150")
        self.assertEqual(decode["attention"][0]["source"]["input_shapes"], "E6")
        self.assertEqual(decode["attention"][0]["inputs"][0]["dtype"], "BF16")
        self.assertEqual(decode["settings"]["KV_DTYPE_DEFAULT"], "fp8_e4m3")
        for plan in (prefill, decode):
            settings = plan["settings"]
            self.assertEqual(settings["PREFILL_TOKENS_DEFAULT"], 6656)
            self.assertEqual(settings["EXPECTED_PREFILL_FULL"], 6656)
            self.assertEqual(settings["EXPECTED_PREFILL_REMAINDER"], 2560)
            self.assertEqual(settings["PAGE_DEFAULT"], 64)
            self.assertEqual(settings["PAGE_SOURCE"], "default")
            self.assertEqual(settings["LOAD_FORMAT_DEFAULT"], "dummy")
            self.assertEqual(settings["TARGET_DEFAULT"], "triton")
            self.assertEqual(settings["DUMP_TARGETS_DEFAULT"], "[]")
            self.assertEqual(plan["capture_targets"], [])
            self.assertIn({"value": 6656, "sheet": "预填充", "cell": "A4"}, plan["sources"]["chunk_size"])

        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({path.name for path in self.output.iterdir()}, {"预填充.sh", "解码.sh"} | SUPPORT_FILES)
        generated = (self.output / "解码.sh").read_bytes()
        self.assertIn(b"STEP_DEFAULT=511\n", generated)
        self.assertIn(b"PROFILE_PREFIX=sglang_decode\n", generated)
        self.assertIn(b"PREFILL_TOKENS_DEFAULT=6656\n", generated)
        self.assertIn(b"DUMP_TARGETS_DEFAULT='[]'\n", generated)
        self.assertNotIn(b"\r\n", generated)
        for support in SUPPORT_FILES:
            source = CLI.parents[1] / "assets" / support
            self.assertEqual((self.output / support).read_text(encoding="utf-8"),
                             source.read_text(encoding="utf-8"))

    def test_derives_chunk_budget_from_prefill_query_axis(self):
        sheets = sample_sheets()
        sheets["预填充"][3] = ["这一次调用 / 1 卡 tp1"]
        write_workbook(self.workbook, sheets)
        result = self.run_cli("--inspect")
        self.assertEqual(result.returncode, 0, result.stderr)
        for plan in json.loads(result.stdout):
            self.assertFalse(plan["errors"])
            self.assertEqual(plan["settings"]["PREFILL_TOKENS_DEFAULT"], 6656)
            self.assertEqual(plan["sources"]["chunk_size"], [
                {"value": 6656, "sheet": "预填充", "cell": "E6", "origin": "shape"},
            ])
            self.assertEqual(plan["settings"]["EXPECTED_PREFILL_REMAINDER"], 2560)

    def test_decode_does_not_inherit_prefill_from_another_scenario(self):
        sheets = sample_sheets()
        sheets["解码"][2] = [COMMON.replace("s150", "s200")]
        write_workbook(self.workbook, sheets)
        result = self.run_cli("--inspect")
        self.assertEqual(result.returncode, 0, result.stderr)
        _, decode = json.loads(result.stdout)
        self.assertFalse(decode["errors"])
        self.assertIsNone(decode["settings"]["PREFILL_TOKENS_DEFAULT"])
        self.assertIsNone(decode["settings"]["EXPECTED_PREFILL_FULL"])

    def test_unique_chunk_shape_wins_over_metadata_and_explicit_override_wins_over_both(self):
        sheets = sample_sheets()
        sheets["预填充"][3] = ["这一次调用 / 1 卡 tp1 / chunk 6144"]
        write_workbook(self.workbook, sheets)
        result = self.run_cli("--inspect")
        self.assertEqual(result.returncode, 0, result.stderr)
        for plan in json.loads(result.stdout):
            self.assertFalse(plan["errors"])
            self.assertEqual(plan["settings"]["PREFILL_TOKENS_DEFAULT"], 6656)
            self.assertEqual(plan["settings"]["EXPECTED_PREFILL_FULL"], 6656)
            self.assertTrue(any(
                all(value in note for value in ("6656", "6144", "预填充!E6", "预填充!A4"))
                for note in plan["notes"]
            ))

        override = self.run_cli("--inspect", "--prefill-chunk-tokens", "6400")
        self.assertEqual(override.returncode, 0, override.stderr)
        for plan in json.loads(override.stdout):
            self.assertFalse(plan["errors"])
            self.assertEqual(plan["settings"]["PREFILL_TOKENS_DEFAULT"], 6400)
            self.assertEqual(plan["parameters"]["prefill_full_tokens"], 6656)
            self.assertEqual(plan["parameters"]["prefill_remainder_tokens"], 2560)
            self.assertIsNone(plan["settings"]["EXPECTED_PREFILL_FULL"])
            self.assertIsNone(plan["settings"]["EXPECTED_PREFILL_REMAINDER"])
            self.assertTrue(any("--prefill-chunk-tokens=6400" in note for note in plan["notes"]))
        disabled = self.run_cli("--inspect", "--prefill-chunk-tokens", "0")
        self.assertEqual(disabled.returncode, 0, disabled.stderr)
        for plan in json.loads(disabled.stdout):
            self.assertFalse(plan["errors"])
            self.assertEqual(plan["settings"]["PREFILL_TOKENS_DEFAULT"], 0)
            self.assertIsNone(plan["settings"]["EXPECTED_PREFILL_FULL"])

    def test_ambiguous_chunk_shape_requires_override_even_with_metadata(self):
        sheets = sample_sheets()
        sheets["预填充"].append([
            "Prefill_Chunk", "embed", "embedding_prefill", "embedding", "[[6400],[32000,2048]]", "[I64,BF16]",
        ])
        write_workbook(self.workbook, sheets)
        conflict = self.run_cli()
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("预填充!E6, 预填充!E10", conflict.stderr)
        self.assertIn("--prefill-chunk-tokens", conflict.stderr)
        override = self.run_cli("--inspect", "--prefill-chunk-tokens", "6656")
        self.assertEqual(override.returncode, 0, override.stderr)
        for plan in json.loads(override.stdout):
            self.assertFalse(plan["errors"])
            self.assertIsNone(plan["settings"]["EXPECTED_PREFILL_FULL"])
            self.assertIsNone(plan["settings"]["EXPECTED_PREFILL_REMAINDER"])

    def test_prefill_non_attention_axes_and_remainder_alias(self):
        sheets = sample_sheets()
        sheets["预填充"] = sheets["预填充"][:5] + [
            ["Prefill_Chunk", "norm", "attn_norm_fused_add", "rms_norm_fused_add", "[[6656,2048],[2048]]", "[BF16,BF16]"],
            ["Prefill_Remainer", "cache", "store_kv_cache", "store_kv_cache", "[[2560,512],[2560,512]]", "[BF16,BF16]"],
            ["Prefill_Chunk", "lm", "lm_head_prefill", "linear", "[[64,2048],[2048,32000]]", "[BF16,BF16]"],
            ["Prefill_Chunk", "gdn", "gdn_rmsnorm_gated", "gdn_rmsnorm_gated", "[[212992,128],[128]]", "[BF16,BF16]"],
        ]
        sheets["预填充"][3] = ["这一次调用 / 1 卡 tp1"]
        write_workbook(self.workbook, sheets)
        result = self.run_cli("--inspect")
        self.assertEqual(result.returncode, 0, result.stderr)
        prefill, decode = json.loads(result.stdout)
        self.assertEqual(prefill["attention"], [])
        self.assertEqual(prefill["operators"][1]["stage"], "Prefill_Remainer")
        for plan in (prefill, decode):
            self.assertFalse(plan["errors"])
            self.assertEqual(plan["settings"]["PREFILL_TOKENS_DEFAULT"], 6656)
            self.assertEqual(plan["settings"]["EXPECTED_PREFILL_REMAINDER"], 2560)

    def test_capture_targets_are_explicit_and_filtered_by_phase(self):
        sheets = sample_sheets()
        sheets["预填充"][3][0] += " / backend fa3"
        write_workbook(self.workbook, sheets)
        options = (
            "--dump-target", "prefill=custom.ops:chunk",
            "--dump-target", "prefill@triton=custom.ops:reduce",
            "--dump-target", "decode@aiter=custom.runtime:forward,power_of_2",
        )
        result = self.run_cli("--inspect", *options)
        self.assertEqual(result.returncode, 0, result.stderr)
        prefill, decode = json.loads(result.stdout)
        self.assertEqual(prefill["capture_targets"], [
            {"backend": None, "target": "custom.ops:chunk", "sampling": "all"},
            {"backend": "triton", "target": "custom.ops:reduce", "sampling": "all"},
        ])
        self.assertEqual(decode["capture_targets"], [
            {"backend": "aiter", "target": "custom.runtime:forward", "sampling": "power_of_2"},
        ])
        self.assertEqual(prefill["parameters"]["backend"], "fa3")
        self.assertEqual(prefill["settings"]["TARGET_DEFAULT"], "triton")

        generated = self.run_cli(*options, "--backend", "aiter")
        self.assertEqual(generated.returncode, 0, generated.stderr)
        script = (self.output / "预填充.sh").read_text(encoding="utf-8")
        self.assertIn("TARGET_DEFAULT=aiter\n", script)
        self.assertIn("backend=fa3 (预填充!A4)", script)
        targets_line = next(line for line in script.splitlines() if line.startswith("DUMP_TARGETS_DEFAULT="))
        self.assertEqual(json.loads(targets_line.split("=", 1)[1].strip("'")), prefill["capture_targets"])

    def test_rejects_invalid_capture_target(self):
        write_workbook(self.workbook, sample_sheets())
        for invalid in ("all=ops:forward", "decode=ops", "decode=ops:forward,every"):
            with self.subTest(target=invalid):
                result = self.run_cli("--dump-target", invalid)
                self.assertEqual(result.returncode, 2)
                self.assertIn("STAGE[@BACKEND]=MODULE:FUNCTION[,power_of_2]", result.stderr)
        invalid_sampling = self.run_cli("--dump-target", "prefill=ops:forward,power_of_2")
        self.assertEqual(invalid_sampling.returncode, 2)
        self.assertIn("power_of_2 sampling requires a decode target", invalid_sampling.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_capture_for_missing_phase(self):
        sheets = sample_sheets()
        del sheets["解码"]
        write_workbook(self.workbook, sheets)
        result = self.run_cli("--dump-target", "decode=ops:forward")
        self.assertEqual(result.returncode, 2)
        self.assertIn("缺少阶段 decode", result.stderr)
        self.assertFalse(self.output.exists())

    def test_decode_without_kv_evidence_uses_valid_midpoint(self):
        sheets = sample_sheets()
        sheets["解码"][5] = ["Decode", "mlp", "gate_proj", "linear", "[[64,2048],[2048,4096]]", "[BF16,BF16]"]
        write_workbook(self.workbook, sheets)
        for options, expected in (((), 511), (("--output-len", "2"), 0)):
            with self.subTest(options=options):
                result = self.run_cli("--inspect", *options)
                self.assertEqual(result.returncode, 0, result.stderr)
                _, decode = json.loads(result.stdout)
                self.assertFalse(decode["errors"])
                self.assertEqual(decode["settings"]["STEP_DEFAULT"], expected)
                self.assertTrue(any("中点" in note for note in decode["notes"]))

    def test_page_size_from_named_physical_layout_metadata_and_override(self):
        sheets = sample_sheets()
        sheets["解码"][4] = [*HEADERS, "input_names"]
        sheets["解码"].append([
            "Decode", "gqa", "flash_attn_with_kvcache", "mha",
            "[[64,1,16,256],[1280,256,2,256],[1280,256,2,256],[64,18]]",
            "[BF16,FP8E4M3,FP8E4M3,I32]", "[q,k_cache,v_cache,block_table]",
        ])
        write_workbook(self.workbook, sheets)
        inferred = self.run_cli("--inspect")
        self.assertEqual(inferred.returncode, 0, inferred.stderr)
        _, decode = json.loads(inferred.stdout)
        self.assertEqual(decode["settings"]["PAGE_DEFAULT"], 256)
        self.assertEqual(decode["settings"]["PAGE_SOURCE"], "physical_layout")
        self.assertEqual(decode["sources"]["page_size"][0]["cell"], "E7")

        sheets["解码"][2].append("页大小")
        sheets["解码"][3].append("32")
        write_workbook(self.workbook, sheets)
        metadata = self.run_cli("--inspect")
        self.assertEqual(metadata.returncode, 0, metadata.stderr)
        _, decode = json.loads(metadata.stdout)
        self.assertEqual(decode["settings"]["PAGE_DEFAULT"], 32)
        self.assertEqual(decode["settings"]["PAGE_SOURCE"], "metadata")
        self.assertEqual(decode["sources"]["page_size"][0]["cell"], "B4")

        explicit = self.run_cli("--inspect", "--page-size", "128", "--backend", "fa3")
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        for plan in json.loads(explicit.stdout):
            self.assertEqual(plan["settings"]["TARGET_DEFAULT"], "fa3")
            self.assertEqual(plan["settings"]["PAGE_DEFAULT"], 128)
            self.assertEqual(plan["settings"]["PAGE_SOURCE"], "override")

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
