"""Workbook selection and call-level grouping without SGLang, torch or a GPU."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_sglang_bench_from_xlsx import HEADERS, sample_sheets, write_workbook


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from inspect_shape_excel import build_cases, inspect_workbook, render_defaults
finally:
    sys.path.pop(0)


def sparse(stage, module, queries, keys):
    batch = 1 if stage.startswith("Prefill") else 32
    kv = [batch, 1, keys, 512]
    name = "sparse_attn_decode" if "Decode" in stage else "sparse_attn_prefill"
    return [stage, module, name, "sparse_attn",
            str([[batch, 64, queries, 512], kv, kv]), "[BF16,FP8E4M3,FP8E4M3]"]


def norm(stage, size, module="block", name="norm"):
    return [stage, module, name, "rms_norm", f"[[{size},128],[128]]", "[BF16,BF16]"]


class ShapeExcelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.book = self.root / "输入.xlsx"

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPTS / "inspect_shape_excel.py"), str(self.book), *args],
            cwd=self.root, capture_output=True, encoding="utf-8",
        )

    def test_sparse_shards_and_draft_keep_working_lengths(self):
        # Reduced version of shape_02_flash_128k_s150, including repeated layers.
        def group(stage, q, hca):
            return [sparse(stage, module, q, k) for module, k in
                    zip(("swa", "hash_csa", "hca", "moe_csa"), (128, 640, hca, 640))]

        def prefill(chunk, keys):
            return [[f"chunk {chunk}"], HEADERS, *group("Prefill_Chunk", 6656, keys),
                    *group("Prefill_Remainder", 3584, 1152)]

        write_workbook(self.book, {
            "prefill_shape": prefill(6656, 664), "prefill_shape_cp8": prefill(53248, 825),
            "decode_shape": [["seqlen 128k/1k / bs256 / s150"], HEADERS,
                             *group("Decode", 6, 1156),
                             *[sparse("Draft_Decode", f"draft_{i}", 5, 128) for i in range(3)]],
        })
        report = inspect_workbook(self.book, target="attention")
        self.assertEqual(len(report["rows"]), 23)
        self.assertEqual(report["sheets"]["prefill_shape_cp8"]["parameters"]["chunk_size"], 53248)

        def resolve(row):
            (b, h, q, d), k, _ = row["input_shapes"]
            if b == 32:
                self.assertEqual(row["context"], 131584)
            return {"q": [b, q, h, d], "visible": k[2], "dtypes": row["input_dtypes"]}

        cases = build_cases(report, resolve)
        self.assertEqual(len(cases), 11)
        self.assertEqual(sum(len(case["sources"]) for case in cases), 23)
        expected = {6656: [128, 640, 664, 825], 3584: [128, 640, 1152], 6: [128, 640, 1156], 5: [128]}
        table = ast.literal_eval(ast.parse(render_defaults(cases)).body[0].value)
        for q, keys in expected.items():
            self.assertEqual([p["visible"] for p in table.values() if p["q"][1] == q], keys)

    def test_distinct_steps_per_module_select_all_inputs_at_lower_middle(self):
        write_workbook(self.book, {"prefill": [HEADERS + ["chunk_index"],
            *[norm("Prefill_Chunk", size) + [step] for step, size in
              [("10", 16), ("0", 4), ("2", 8), ("2", 9), ("9", 12)]],
            norm("Prefill_Chunk", 3, "other") + ["0"],
            norm("Prefill_Remainer", 2), norm("Prefill_Remainder", 8),
        ]})
        report = inspect_workbook(self.book, target="norm")
        self.assertEqual([row["step"] for row in report["rows"]], [2, 2, 0, None, None])
        cases = build_cases(report, lambda r: {"tokens": r["input_shapes"][0][0]})
        self.assertEqual([c["params"]["tokens"] for c in cases], [8, 9, 3, 2])
        self.assertEqual([s["row"] for s in cases[0]["sources"]], [4, 9])

    def test_chunk_labels_slice_suffix_and_only_tail(self):
        write_workbook(self.book, {
            "p": [HEADERS, *[norm(f"Prefill_Chunk_{step}", step) for step in (30, 10, 20)],
                  norm("Prefill_Chunk", 40, name="score_slice0"),
                  norm("Prefill_Chunk", 50, name="score_slice1")],
            "tail": [HEADERS, norm("Prefill_Remainder", 7)],
        })
        rows = inspect_workbook(self.book, op_types="rms_norm")["rows"]
        self.assertEqual([r["input_shapes"][0][0] for r in rows], [20, 40, 50, 7])
        self.assertEqual(rows[-1]["phase"], "prefill_remainder")

    def test_decode_explicit_numbering_and_missing_step(self):
        write_workbook(self.book, {"解码": [["输入 100 / 输出 9"], HEADERS + ["decode_step"],
                                        *[sparse("Decode", "a", 1, 64) + [str(step)] for step in (0, 3, 4, 7)]]})
        for base in (0, 1):
            rows = inspect_workbook(self.book, target="attention", decode_step_base=base)["rows"]
            self.assertEqual([(r["step"], r["context"]) for r in rows], [(3 + base, 104)])
        write_workbook(self.book, {"d": [["input_len=8 output_len=8"], HEADERS, sparse("Decode_99", "a", 1, 64)]})
        with self.assertRaisesRegex(ValueError, "midpoint step 3"):
            inspect_workbook(self.book, target="attention")

    def test_moe_does_not_require_attention_lengths_or_rewrite_local_shapes(self):
        def gemm(stage, m, step):
            return [stage, "layer", "moe_gate_up", "moe_grouped_gemm",
                    f"[[32,{m},4096],[32,4096,4096]]", "[FP4E2M1,FP4E2M1]", step]

        write_workbook(self.book, {"moe": [
            ["chunk 53248"], HEADERS + ["step"],
            gemm("Prefill_Chunk", 1248, ""), gemm("Prefill_Remainder", 672, ""),
            gemm("Decode", 36, "0"), gemm("Decode", 30, "1"),
        ]})
        report = inspect_workbook(self.book, target="moe", op_names=["moe_gate_up"])
        cases = build_cases(report, lambda r: {"inputs": r["input_shapes"], "dtypes": r["input_dtypes"]})
        self.assertEqual([c["params"]["inputs"][0][1] for c in cases], [1248, 672, 36, 30])

    def test_mixed_steps_and_conflicting_metadata_fail_locally(self):
        write_workbook(self.book, {"p": [HEADERS + ["step"], norm("Chunk", 1) + ["0"], norm("Chunk", 2)]})
        with self.assertRaisesRegex(ValueError, "rows .*3.* missing step"):
            inspect_workbook(self.book, target="norm")
        write_workbook(self.book, {"d": [["输入 100 / 输出 8 / 输出 9"], HEADERS, norm("Decode", 2)]})
        report = inspect_workbook(self.book, target="norm")
        self.assertIsNone(report["rows"][0]["context"])
        self.assertIn("Conflicting output_len", report["sheets"]["d"]["errors"][0])

    def test_group_by_resolved_layout_and_scalar_not_raw_cells_or_key(self):
        write_workbook(self.book, {"s": [HEADERS, *[norm("Decode", 64, m) for m in ("a", "b", "c", "d")]]})
        report = inspect_workbook(self.book, target="norm")
        reused = {}

        def resolve(row):
            module = row["module"]
            reused.update(layout="HND" if module != "b" else "NHD", split=2 if module == "c" else 1)
            return reused

        cases = build_cases(report, resolve, case_name=lambda p: f"{p['layout']}_{p['split']}")
        self.assertEqual([c["name"] for c in cases], ["HND_1", "NHD_1", "HND_2"])
        self.assertEqual(cases[1]["params"]["layout"], "NHD")
        self.assertEqual([s["module"] for s in cases[0]["sources"]], ["a", "d"])
        with self.assertRaisesRegex(ValueError, "s!E3.*duplicate"):
            build_cases(report, resolve, case_name=lambda p: "same")
        with self.assertRaisesRegex(ValueError, "s!E2.*stride"):
            build_cases(report, lambda r: {"stride": r["stride"]})

    def test_skip_only_confirmed_empty_tail_and_preserve_optional_shapes(self):
        write_workbook(self.book, {"p": [HEADERS,
            ["Chunk", "", "mix", "", "[[3],null,[]]", "[I32,None,F32]"],
            ["Remainder", "", "mix", "", "[[0],null,[]]", "[I32,None,F32]"],
        ]})
        report = inspect_workbook(self.book, target="mix")
        cases = build_cases(report, lambda r: {"shape": r["input_shapes"]} if r["input_shapes"][0][0] else None)
        self.assertEqual([c["params"] for c in cases], [{"shape": [[3], None, []]}])
        with self.assertRaisesRegex(ValueError, "No runnable cases"):
            build_cases(report, lambda r: None)

    def test_exact_match_and_target_only_diagnostics(self):
        write_workbook(self.book, {"p": [HEADERS, norm("Chunk", 4),
                                         ["Chunk", "other", "norm_ext", "misc", "oops", "[FP8]"]]})
        report = inspect_workbook(self.book, op_names="norm", modules=["block"], stages=["Chunk"])
        self.assertEqual([r["op_name"] for r in report["rows"]], ["norm"])
        self.assertEqual(report["sheets"]["p"]["errors"], [])
        with self.assertRaisesRegex(ValueError, "p!E3.*input_shapes"):
            inspect_workbook(self.book, op_names="norm_ext")
        with self.assertRaisesRegex(ValueError, "No matching"):
            inspect_workbook(self.book, op_names="norm_extra")
        with self.assertRaisesRegex(ValueError, "Unknown sheets"):
            inspect_workbook(self.book, op_names="norm", sheets=["p", "missing"])

    def test_no_target_refuses_before_opening_file(self):
        for options in ({}, {"sheets": ["p"]}, {"modules": ["moe"]}, {"target": "  "}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "--target"):
                inspect_workbook(self.book, **options)

    def test_attention_and_moe_filters_ignore_unrelated_operators_in_the_same_module(self):
        write_workbook(self.book, {"p": [
            HEADERS,
            sparse("Decode", "v4_moe_HCA_decode", 6, 640),
            ["Decode", "v4_moe_HCA_decode", "moe_gate_up", "moe_grouped_gemm", "[[32,36,4096]]", "[FP4]"],
            ["Decode", "v4_moe_HCA_decode", "moe_gate_scoring", "linear", "[[32,256]]", "[BF16]"],
            ["Decode", "x", "attn_norm", "rms_norm", "not a shape", "bad"],
            ["Decode", "x", "hc_pre_attn_fused", "mhc_pre_fused", "not a shape", "bad"],
            ["Decode", "x", "gqa_paged_attn", "mha", "[[64,16,1,256]]", "[BF16]"],
        ]})
        for options, expected in [
            ({"target": "Attention"}, [2, 7]),
            ({"target": "attention", "op_names": "sparse_attn_decode"}, [2]),
            ({"target": "moe"}, [3, 4]),
            ({"target": "moe", "op_types": "moe_grouped_gemm"}, [3]),
        ]:
            with self.subTest(options=options):
                report = inspect_workbook(self.book, **options)
                self.assertEqual([r["row"] for r in report["rows"]], expected)
                self.assertEqual(report["sheets"]["p"]["errors"], [])
        listed = inspect_workbook(self.book, list_ops=True)
        self.assertFalse(listed["sheets"]["p"]["errors"])
        self.assertEqual(listed["rows"], [])
        self.assertEqual(len(listed["sheets"]["p"]["operators"]), 6)

    def test_cli_lists_names_and_keeps_pt_report_separate(self):
        write_workbook(self.book, sample_sheets())
        listed = self.cli("--list-ops", "--sheet", "解码")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        ops = json.loads(listed.stdout)["sheets"]["解码"]["operators"]
        self.assertEqual([o["op_name"] for o in ops], ["gqa_paged_attn"])
        path = self.root / "excel_inputs.json"
        selected = self.cli("--op-name", "gqa_paged_attn", "--report", str(path))
        self.assertEqual(selected.returncode, 0, selected.stderr)
        row, = json.loads(path.read_text(encoding="utf-8"))["rows"]
        self.assertEqual((row["context"], row["shape_cell"]), (4608, "E6"))
        pt = self.root / "input_shapes.json"
        pt.write_bytes(b'{"selected_cases":[{"source":"op-a1.pt"}]}')
        refused = self.cli("--target", "attention", "--report", str(pt))
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(json.loads(pt.read_bytes())["selected_cases"][0]["source"], "op-a1.pt")
