"""Regression boundaries between per-operator workbooks and mixed stage size tabs."""
from argparse import Namespace
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_sglang_bench_from_xlsx import write_workbook
from test_sglang_module_workbook import short

SKILL = Path(__file__).resolve().parents[1] / "skills" / "sglang-bench-from-xlsx"
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "assets")]
try:
    import module_plan
    from generate_bench import compile_book
    from module_runner import parse
    from module_source import SourceTree
    from module_sizes import read_size_tables
    from module_schedule import _filter_sizes, size_selection, steps
    from module_sglang import _config, _layout, _server_options, _resolve_args
finally:
    del sys.path[:2]


class SizeWorkbooks(unittest.TestCase):
    def test_hy4_sink_rejection_preserves_other_errors(self):
        def reject(**options):
            raise ValueError("Learnable DSA attention sinks require a bfloat16 KV cache")
        bench = Namespace(ServerArgs=reject)
        with self.assertRaisesRegex(NotImplementedError, "HY4 sinks with FP8"):
            _resolve_args(bench, dict(kv_cache_dtype="fp8_e4m3"), dict(family="hy4"))
        with self.assertRaises(ValueError):
            _resolve_args(bench, dict(kv_cache_dtype="fp8_e4m3"), dict(family="glm"))

    def test_old_format_and_header_take_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "基础模型优化.xlsx"
            write_workbook(path, short())
            with patch("module_sizes._rows", side_effect=AssertionError("unexpected size table")):
                before = module_plan.plan_workbook(path)
            with patch.object(module_plan, "plan_sizes", return_value=None):
                self.assertEqual(before, module_plan.plan_workbook(path))
            write_workbook(path, {"hy4 size": short()["prefill_shape"]})
            self.assertIsNone(read_size_tables(path))

    def test_distinct_sizes_and_exact_selection(self):
        cases = [
            dict(id=f"{role}{i}", rank=0, stage="decode", input_len=16384, module="layer",
                 source_stage=role, phase=role, targets=[33], batch=b, q_tokens=b * 6)
            for role in ("V", "E") for i, b in enumerate([16, 8, 4, 12, 12])]
        cfg = dict(cases=cases, stage="decode")
        args = Namespace(row=None, module=None, phase=None, input_len=None, bs=None)
        self.assertEqual(set(_filter_sizes(cfg, args)), {f"{r}{i}" for r in "VE" for i in (0, 2, 3, 4)})
        args.bs = 8
        self.assertEqual(set(_filter_sizes(cfg, args)), {"V1", "E1"})
        args.bs = 32
        with self.assertRaisesRegex(ValueError, "no matching case"):
            _filter_sizes(cfg, args)
        args.bs, args.all_cases = None, True
        self.assertEqual(len(_filter_sizes(cfg, args)), len(cases))

    @unittest.skipUnless(os.getenv("SGLANG_SIZE_WORKBOOK") and os.getenv("SGLANG_TEST_SOURCE"),
                         "set SGLANG_SIZE_WORKBOOK and SGLANG_TEST_SOURCE to test native plans")
    def test_reference_host_api_and_selectors(self):
        path = Path(os.environ["SGLANG_SIZE_WORKBOOK"])
        source = SourceTree(os.environ["SGLANG_TEST_SOURCE"])
        request = Namespace(workbook=path, seed=17, rank=0, prefill_chunk_tokens=None, page_size=None,
                            op_type=None, dump_target=[], capture_attention=True)
        with tempfile.TemporaryDirectory() as directory, patch.object(
                sys, "path", [str(SKILL / "scripts"), str(SKILL / "assets")] + sys.path):
            for sheet in compile_book(path, request, source):
                f = Path(directory) / (sheet["stem"] + ".json")
                f.write_text(json.dumps(sheet), encoding="utf-8")

                def select(*args):
                    _, _, groups = parse([str(f), *args, "--dry-run"])
                    return [c for group in groups for c in group]

                full = select("--all-cases")
                self.assertEqual(len(full), len(sheet["cases"]))
                self.assertEqual({c["id"] for c in select()}, {c["id"] for c in full if c["default_selected"]})
                for case in full:
                    if case.get("unsupported_reason"):
                        self.assertEqual(case["module"], "hy4_dfly", case["unsupported_reason"])
                        continue
                    self.assertEqual(_config(case)["num_hidden_layers"], 1)
                    opts = _server_options(case, case["backend"], 17, Path(directory))
                    self.assertEqual((opts["tp_size"], opts["load_format"]), (1, "dummy"))
                    self.assertNotIn("dsa_decode_backend", opts)
                    if sheet["variant"] == "glm_5_3":
                        self.assertEqual(opts["max_total_tokens"], 397312)
                if sheet["variant"] == "glm_5_3" and sheet["stage"] == "decode":
                    picked = select("--input-len", "16384", "--bs", "8")
                    self.assertEqual({c["source_stage"]: c["q_tokens"] for c in picked},
                                     {"V": 48, "D": 8, "E": 48})
                    error = io.StringIO()
                    with self.assertRaises(SystemExit), contextlib.redirect_stderr(error):
                        select("--input-len", "112640", "--bs", "16")
                    self.assertIn("no matching case", error.getvalue())
                if sheet["variant"] == "glm_5_3" and sheet["stage"] == "prefill":
                    picked = select("--input-len", "16384", "--q-tokens", "2688")
                    self.assertEqual({c["q_tokens"] for c in picked}, {2688})
                if sheet["variant"] == "ds_mxfp4" and sheet["stage"] == "prefill":
                    self.assertEqual({c["q_tokens"] for c in full}, {3584, 3840, 4096})

    @unittest.skipUnless(os.getenv("SGLANG_SIZE_WORKBOOK"), "set SGLANG_SIZE_WORKBOOK to 基础模型优化.xlsx")
    def test_reference_table_boundaries_and_schedule(self):
        path = Path(os.environ["SGLANG_SIZE_WORKBOOK"])
        plans = module_plan.plan_workbook(path)
        self.assertEqual(Counter(c["variant"] for c in plans),
                         dict(ds_channel_fp8=2, ds_mxfp4=2, glm_5_3=2, hy4=2))
        by_stage = {(s["variant"], s["stage"]): s["cases"] for s in plans}
        self.assertEqual(len(by_stage), 8)
        for (variant, stage), cases in by_stage.items():
            picked = size_selection(cases)
            self.assertEqual(len(cases), len({c["id"] for c in cases}))
            if variant == "glm_5_3":
                def sizes(chosen):
                    return {(c["source_stage"], c["input_len"], c["batch" if stage == "decode" else "q_tokens"])
                            for c in cases if not chosen or c["id"] in picked}
                self.assertEqual((len(sizes(True)), len(sizes(False))),
                                 (12, 26) if stage == "prefill" else (18, 30))
                if stage == "decode":
                    self.assertNotIn(("V", 112640, 16), sizes(False))
            if variant == "hy4" and stage == "decode":
                self.assertEqual({c["batch"] for c in cases if c["id"] in picked}, {1, 9, 32})
            for c in cases:
                self.assertEqual(c["row"], c["attention_row"])
                if c.get("unsupported_reason"):
                    self.assertEqual(c["module"], "hy4_dfly")
                    continue
                items = list(steps(c, 1, 17))
                self.assertEqual(len(items), c["substeps"])
                for step in items:
                    total = [n + m for n, m in zip(step["query_lens"], step["prefix_lens"])]
                    self.assertEqual(sum(step["query_lens"]), c["q_tokens"])
                    _layout(dict(c, max_requests=len(total), max_context=max(total),
                                 max_tokens=sum(total), max_queries=c["q_tokens"]), step)
                    if c.get("accept_length") == 3.7:
                        self.assertLessEqual(set(step["accepted"]), {3, 4})
