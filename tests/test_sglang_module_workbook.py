"""Host-only tests for module boundaries, source attribution and rank-local shapes."""

import collections
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from test_sglang_bench_from_xlsx import HEADERS, write_workbook

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "sglang-bench-from-xlsx" / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from module_plan import WorkbookError, plan_workbook
finally:
    sys.path.pop(0)


COMMON = "Qwen3.5-35B-A3B FP8 / s150 / 框架 sglang / 输入 4096 / 输出 1024 / memory_ratio 0.7"
TYPES = "[BF16,FP8E4M3,FP8E4M3]"


def attn(stage, module, q, kv, batch=1, name="gqa_attention", width=256):
    shapes = [[batch, 16, q, width]] + [[batch, 2, kv, width]] * 2
    return [stage, module, name, "mha", json.dumps(shapes), TYPES]


def norm(stage, module, tokens, hidden=2048):
    return [stage, module, "attn_norm_fused_add", "rms_norm_fused_add",
            json.dumps([[tokens, hidden], [hidden]]), "[BF16,BF16]"]


def short():
    return {
        "prefill_shape": [
            [COMMON], ["这一次调用 / tp1 / chunk 8000"], HEADERS,
            norm("Prefill_Chunk", "full", 6656),
            attn("Prefill_Chunk", "full", 6656, 4096),
            ["Prefill_Chunk", "out", "lm_head_prefill", "linear", "[[64,2048]]", "[BF16]"],
            norm("Prefill_Remainer", "full", 2560),
            attn("Prefill_Remainer", "full", 2560, 4096),
        ],
        "decode_shape": [
            [COMMON], ["同一次调用 / bs64 / 不开投机"], HEADERS,
            norm("Decode", "full", 64),
            attn("Decode", "full", 1, 4608, 64, "gqa_paged_attn"),
        ],
    }


class ModuleWorkbooks(unittest.TestCase):
    def plan(self, sheets, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shapes.xlsx"
            write_workbook(path, sheets)
            return plan_workbook(path, **kwargs)

    def test_packed_budget_and_tail_inherit_by_call(self):
        p, d = self.plan(short())
        full, tail = p["cases"]
        self.assertEqual([sum(s["query_lens"]) for s in full["chunks"]], [6656] * 39)
        self.assertEqual(tail["query_lens"], [2560])
        self.assertEqual(tail["prefix_lens"], [1536])
        self.assertEqual((p["chunk_size"], d["chunk_size"]), (6656, 6656))
        self.assertIn("A2=8000", " ".join(p["notes"]))
        self.assertIn("E4=6656", " ".join(p["notes"]))
        self.assertEqual(d["cases"][0]["kv_len"], 4608)
        self.assertIsNone(d["cases"][0]["page_size"])
        self.assertEqual(full["group"], tail["group"])
        self.assertNotEqual(full["id"], tail["id"])

    def test_conflicting_axes_need_explicit_budget(self):
        sheets = short()
        sheets["prefill_shape"].insert(4, norm("Prefill_Chunk", "full", 1024))
        with self.assertRaisesRegex(WorkbookError, r"E4=6656.*E5=1024.*--prefill-chunk-tokens"):
            self.plan(sheets)
        prefill, decode = self.plan(sheets, chunk_tokens=6656)
        self.assertEqual(prefill["chunk_source"], "override")
        self.assertEqual(decode["chunk_size"], 6656)

    def test_cp_rank_pp_and_slices(self):
        stage = "Prefill_PP_Stage1_L30-L61"
        sheet, = self.plan({"prefill_shape_cp8": [
            [COMMON.replace("4096", "131072")],
            ["16 卡 tp8 cp8 pp2 ep8 / chunk 53248"], HEADERS,
            [stage, "embedding", "embedding_prefill", "embedding", "[[53248]]", "I64"],
            norm(stage, "m", 6656),
            attn(stage, "m", 6656, 53248, name="gqa_attention_slice0"),
            attn(stage, "m", 6656, 106496, name="gqa_attention_slice1"),
        ]}, rank=1)
        a, b = sheet["cases"]
        self.assertEqual((sheet["local_chunk_tokens"], sheet["chunk_size"]), (6656, 53248))
        self.assertEqual((a["rank"], b["pp_stage"]), (9, 1))
        self.assertEqual((a["prefix_lens"], b["prefix_lens"]), ([46592], [99840]))
        self.assertEqual(a["targets"], [6])
        self.assertEqual(b["targets"], [7])
        self.assertEqual(a["group"], b["group"])

    def test_mtp_context_and_derived_phase(self):
        sheet, = self.plan({"decode_shape": [
            [COMMON], ['tp8 dp4 ep8 / bs192 / 投机解码 mtp: mtp_param="314", mtp_acceptance_rate=0.8'],
            HEADERS, norm("Decode", "full", 192), attn("Decode", "full", 4, 4608, 48),
            norm("NextN_Decode", "mtp_layer", 48), attn("NextN_Decode", "mtp_layer", 1, 4608, 48),
        ]})
        verify, draft, extend = sheet["cases"]
        self.assertEqual([c["phase"] for c in sheet["cases"]], ["target_verify", "draft_decode", "draft_extend"])
        self.assertEqual([c["substeps"] for c in sheet["cases"]], [1, 2, 1])
        self.assertEqual(draft["group"], extend["group"])
        self.assertNotEqual(verify["group"], draft["group"])
        self.assertEqual((extend["derived"], extend["row"]), (True, 7))
        self.assertEqual(extend["logical_shapes"][0], [48, 16, 4, 256])
        self.assertEqual(extend["ops"][-1]["input_shapes"][0], [48, 16, 1, 256])
        self.assertEqual(sheet["attention_tp"], 2)
        self.assertAlmostEqual(sheet["accept_length"], 2.952)

    def test_one_step_does_not_invent_decode_and_explicit_extend_wins(self):
        sheet, = self.plan({"decode_shape": [
            [COMMON], ['tp1 / bs1 / mtp_param="112"'], HEADERS,
            norm("NextN_Decode", "draft", 1), attn("NextN_Decode", "draft", 1, 4608),
            norm("Draft_Extend", "draft", 2), attn("Draft_Extend", "draft", 2, 4608),
        ]})
        decode, extend = sheet["cases"]
        self.assertIn("no draft decode", decode["unsupported_reason"])
        self.assertFalse(extend["derived"])
        self.assertEqual(extend["phase"], "draft_extend")

    def test_zero_and_one_step_can_still_derive_extend(self):
        for n in (0, 1):
            with self.subTest(n=n):
                sheet, = self.plan({"decode_shape": [
                    [COMMON], [f'tp1 / bs1 / mtp_param="{n}1{n + 1}"'], HEADERS,
                    norm("NextN_Decode", "draft", 1), attn("NextN_Decode", "draft", 1, 4608),
                ]})
                decode, extend = sheet["cases"]
                self.assertIn("no draft decode", decode["unsupported_reason"])
                self.assertNotIn("unsupported_reason", extend)
                self.assertEqual((extend["phase"], extend["q_len"]), ("draft_extend", n + 1))

    def test_target_outside_attention_slices_is_not_duplicated(self):
        rows = [[COMMON], ["tp1 / chunk 2048"], HEADERS, norm("Prefill_Chunk", "moe", 2048),
                attn("Prefill_Chunk", "moe", 2048, 2048, name="gqa_attention_slice0"),
                attn("Prefill_Chunk", "moe", 2048, 4096, name="gqa_attention_slice1"),
                ["Prefill_Chunk", "moe", "moe_gate_scoring", "route", "[[2048,128]]", "BF16"]]
        sheet, = self.plan({"prefill_shape": rows}, op_types=["moe_gate_scoring"])
        case, = sheet["cases"]
        self.assertEqual((case["row"], case["targets"], case["attention_row"]), (7, [7], 5))
        self.assertEqual(case["op_type"], "route")
        self.assertEqual(len(case["ops"]), 4)
        mixed, = self.plan({"prefill_shape": rows}, op_types=["attention", "route"])
        self.assertEqual([c["targets"] for c in mixed["cases"]], [[5, 7], [6]])

    def test_dspark_keeps_roles_and_complete_module(self):
        stage = "Draft_Decode"
        rows = [[COMMON.replace("Qwen3.5-35B-A3B", "DeepSeek-V4-Flash")],
                ["tp8 dp8 ep8 / bs256 / 投机解码 dspark / D=5"], [*HEADERS, "output_shapes", "layer_count"]]
        for module in ("dspark_body_1", "dspark_body_2"):
            rows.extend([
                [stage, module, "hc_pre_attn_fused", "hc", "[[160,16384]]", "BF16"],
                norm(stage, module, 160, 4096),
                [stage, module, "sparse_attn_decode", "sparse_attn",
                 "[[32,64,5,512],[32,1,128,512],[32,1,128,512]]", TYPES],
                [stage, module, "hc_post_ffn_fused", "hc", "[[160,4096]]", "BF16", "[[160,4,4096]]", "1"],
            ])
        sheet, = self.plan({"decode_shape": rows})
        a, b = sheet["cases"]
        self.assertEqual((a["phase"], b["phase"]), ("dspark", "dspark"))
        self.assertEqual((a["kv_len"], a["page_size"]), (128, None))
        self.assertNotEqual(a["group"], b["group"])
        self.assertEqual([o["row"] for o in a["ops"]], [4, 5, 6, 7])
        self.assertEqual(b["previous_op"]["output_shapes"], [[160, 4, 4096]])
        self.assertEqual(b["previous_op"]["output_shape_cell"], "G7")

    def test_unknown_layout_is_reported_without_guessing(self):
        sheets = short()
        sheets["decode_shape"][-1][4] = "[[64,16,256],[64,2,4608,256],[64,2,4608,256]]"
        p, d = self.plan(sheets, op_types=["gqa_paged_attn"])
        self.assertFalse(p["cases"])
        self.assertIn("logical Q", d["cases"][0]["unsupported_reason"])

    @unittest.skipUnless(os.getenv("SGLANG_SHAPE_FIXTURES"), "set SGLANG_SHAPE_FIXTURES for workbook integration")
    def test_full_directory(self):
        root = Path(os.environ["SGLANG_SHAPE_FIXTURES"])
        tabs = [tab for path in sorted(root.glob("shape*.xlsx")) for tab in plan_workbook(path)]
        self.assertEqual(len(tabs), 36)
        self.assertFalse([c["id"] for t in tabs for c in t["cases"] if c.get("unsupported_reason")])
        rows = [c for t in tabs for c in t["cases"] if not c["derived"]]
        self.assertEqual(collections.Counter(c["op_type"] for c in rows),
                         {"mha": 156, "mla": 24, "sparse_attn": 123})
        self.assertEqual(sum(c["derived"] for t in tabs for c in t["cases"]), 5)
        for tab in tabs:
            expected = [o["row"] for o in tab["operators"] if o["op_type"] in ("mha", "mla", "sparse_attn")]
            self.assertEqual(expected, [c["row"] for c in tab["cases"] if not c["derived"]])
        sample = next(t for t in tabs if t["workbook"].startswith("shape_07") and t["stage"] == "prefill")
        self.assertEqual((sample["full_chunks"], sample["local_remainder_tokens"]), (39, 2560))


if __name__ == "__main__":
    unittest.main()
