"""Host-only checks for representative prefill rows and their actual packed chunks."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx"
PATH = [str(SKILL / "assets"), str(SKILL / "scripts"), *sys.path]
with patch.object(sys, "path", PATH):
    from module_plan import _prefill_steps, plan_workbook
    from module_schedule import build_groups, prefill_selection, summary


def chunk(index, query, prefix):
    return dict(chunk_index=index, query_lens=query, prefix_lens=prefix, position_lens=prefix)


def case(row, depth, q=16, stage="Prefill_Chunk", **kwargs):
    c = dict(id=f"r{row}_prefill", phase="prefill", group="g1", family="qwen",
             row=row, targets=[row], source_stage=stage, module="layer", pp_stage=0, rank=0,
             op_name=f"gqa_attention_slice{row}", derived=False, local_chunk_tokens=16,
             logical_shapes=[[1, 8, q, 64]], query_lens=[q], kv_len=depth, q_len=q,
             q_heads=8, kv_heads=1, head_dim=64, v_dim=64, hidden_size=512,
             input_len=128, batch=1, ops=[], dtype="bfloat16", kv_dtype="bfloat16",
             native=dict(module="fixture", class_name="Block", source={"sha256": "test"}),
             chunks=[chunk(0, [q], [depth - q])])
    c.update(kwargs)
    return c


def scheduled(cases, **flags):
    cfg = dict(stage="prefill", cases=cases, capture_attention=False, dump_targets=[])
    args = SimpleNamespace(row=None, phase=None, module=None, page_size=None, seed=17,
                           rounds=1, profile=True, dump=False, one_chunk=False)
    vars(args).update(flags)
    return [c for group in build_groups(cfg, args) for c in group]


class PrefillSelection(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", PATH))

    def test_select_real_upper_median_by_depth_and_keep_equal_depth_tail(self):
        cases = [case(i, depth) for i, depth in enumerate([128, 64, 32, 96, 96], 1)]
        cases.append(case(6, 128, q=8, stage="Prefill_Remainer"))
        default = scheduled(cases)
        self.assertEqual([c["row"] for c in default], [1, 3, 4, 6])
        self.assertIn("upper median", default[2]["selection_reason"])
        self.assertIn("remainder", default[3]["selection_reason"])
        self.assertEqual([c["row"] for c in scheduled(cases, one_chunk=True)], list(range(1, 7)))
        for i in (2, 5):
            selected, = scheduled(cases, row=i)
            self.assertEqual(selected["row"], i)
        self.assertTrue(all("steps" not in c for c in cases))

    def test_pp_module_and_q_layout_are_separate(self):
        cases = [case(i, i * 16, stage="Prefill_PP_Stage0_L0-L30") for i in range(1, 6)]
        cases += [case(6, 32, module="other"), case(7, 32, pp_stage=1), case(8, 32, q=8),
                  case(9, 32, stage="Prefill_Once"), case(10, 32, stage="Prefill_Remainder")]
        self.assertEqual([c["row"] for c in scheduled(cases)], [1, 3, 5, 6, 7, 8, 9, 10])

    def test_short_terminal_slice_is_not_the_largest_full_chunk(self):
        cases = [case(1, 16), case(2, 32), case(3, 128, q=8, short_final_slice=True)]
        full, second, tail = scheduled(cases)
        self.assertEqual((full["row"], second["row"], tail["row"]), (1, 2, 3))
        self.assertIn("short final slice", tail["selection_reason"])
        self.assertEqual(tail["prefix_lens"], [120])

    def test_explicit_budget_changes_full_slices_but_not_observed_short_tail(self):
        for actual, override, expected in ((16, 24, 24), (8, 4, 8), (8, 24, 8)):
            with self.subTest(actual=actual, override=override):
                sheet = dict(input_len=128, local_chunk_tokens=override, chunk_source="override")
                prior = dict(op_name="mha_slice0", input_shapes=[[1, 8, 16, 64]])
                op = dict(op_name="mha_slice1", input_shapes=[[1, 8, actual, 64]],
                          shape_cell="F18", stage="Prefill_Chunk")
                c = case(18, 128, q=actual, ops=[prior, op], differences=[])
                step, = _prefill_steps(sheet, op, c)
                self.assertEqual(step["query_lens"], [expected])
                self.assertEqual(step["prefix_lens"], [128 - expected])
                self.assertEqual(bool(c.get("short_final_slice")), actual < 16)

    def test_matching_query_and_dense_depth_beat_the_middle_index(self):
        chunks = [chunk(0, [16], [0]), chunk(1, [8, 8], [64, 0]),
                  chunk(2, [16], [64]), chunk(3, [16], [96])]
        original = case(22, 112, chunks=chunks)
        c, = scheduled([original])
        self.assertEqual(c["selected_chunk_index"], 3)
        self.assertEqual(c["prefix_lens"], [96])
        self.assertEqual(c["max_context"], 112)
        self.assertEqual(len(c["steps"]), 1)
        self.assertEqual(c["steps"][0]["round"], 0)
        self.assertTrue(c["steps"][0]["profile"])
        legacy, = scheduled([original], one_chunk=True)
        self.assertEqual(legacy["selected_chunk_index"], 0)
        self.assertEqual(len(original["chunks"]), 4)

    def test_sparse_window_is_not_full_context_and_missing_chunks_are_not_invented(self):
        chunks = [chunk(0, [16], [0]), chunk(1, [8, 8], [64, 0]), chunk(2, [16], [60])]
        v4 = case(22, 16, family="v4", chunks=chunks)
        with patch("module_schedule.estimate", return_value={}):
            c, = scheduled([v4])
        evidence, = summary([c], 0)["cases"]
        self.assertEqual(evidence["selected_chunk_index"], 2)
        self.assertEqual(evidence["query_lens"], [16])
        self.assertEqual(evidence["prefix_lens"], [60])
        self.assertIn("midpoint", evidence["selection_reason"])
        empty, = scheduled([case(1, 16, chunks=[])])
        self.assertIn("no forwards", empty["unsupported_reason"])
        self.assertNotIn("steps", empty)

    @unittest.skipUnless(os.getenv("SGLANG_SHAPE_FIXTURES"), "original workbook directory")
    def test_real_prefill_sheets_and_source_row_coverage(self):
        root = Path(os.environ["SGLANG_SHAPE_FIXTURES"])
        sheets = {}
        for path in sorted(root.glob("shape*.xlsx")):
            for tab in plan_workbook(path):
                if tab["stage"] != "prefill":
                    continue
                originals = tab["cases"]
                for c in originals:
                    # This test runs before binding a SGLang source tree.
                    c["native"] = dict(module="fixture", class_name="Block", source={"sha256": "test"})
                with patch("module_schedule.estimate", return_value={}):
                    actual = scheduled(originals)
                    first = scheduled(originals, one_chunk=True)
                self.assertEqual(len(first), len(originals))
                self.assertEqual({c["id"] for c in actual}, set(prefill_selection(originals)))
                for c in actual:
                    step, = c["steps"]
                    self.assertEqual(step["round"], 0)
                    self.assertEqual(c["selected_chunk_index"], step["chunk_index"])
                    self.assertEqual(c["query_lens"], step["query_lens"])
                    self.assertEqual(c["prefix_lens"], step["prefix_lens"])
                sheets[path.stem, tab["sheet"]] = {c["row"]: c for c in actual}
        self.assertEqual(len(sheets), 23)
        v4 = sheets["shape_01_flash_64k_s150", "prefill_shape"]
        self.assertEqual(len(v4), 8)
        self.assertEqual(v4[22]["selected_chunk_index"], 64)
        self.assertEqual(v4[22]["prefix_lens"], [32768])
        self.assertEqual(v4[22]["query_lens"], [6656])
        self.assertEqual(v4[272]["query_lens"], [5120])
        cp = sheets["shape_01_flash_64k_s150", "prefill_shape_cp8"]
        self.assertEqual(cp[22]["prefix_lens"], [32768])
        self.assertEqual(set(sheets["shape_08_q35_mxfp4_128k_s150", "prefill_shape"]), {39, 49, 58, 114})
        kimi = sheets["shape_09_kimi26_128k_s2000", "prefill_shape"]
        self.assertEqual(set(kimi), {16, 25, 34, 35, 53, 62, 71, 72})
        self.assertEqual(kimi[35]["query_lens"], [4608])
        self.assertIn("short final slice", kimi[35]["selection_reason"])
        self.assertEqual(sheets["shape_09_kimi26_128k_s2000", "prefill_shape_cp8"][18]["query_lens"], [3072])


if __name__ == "__main__":
    unittest.main()
