"""CPU contracts for DeepSeek V4.1 sectioned tables and paged replay."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx"
PATH = [str(ROOT / "scripts"), str(ROOT / "assets"), *sys.path]
with patch.object(sys, "path", PATH):
    from module_models import deepseek_v4 as v4, v4_cache
    from module_sizes import _normalize
    from module_sglang import _config, _server_options
    from sizes_v4 import WorkbookError, cases


def table(mx=False):
    rows = {
        3: dict(B="DeepSeek-4.1-Flash", C="原生-MXFP4" if mx else "Channel-FP8-W8A8",
                D="110K/1K" if mx else "4K、64K / 1K", G="3.7/5"),
        4: dict(A="部署 SGLang 0.5.22 TP8 / Attention DP8 / EP8 chunk 32768，单卡满块 4096 page 256"),
        43: dict(B="C2 · L2, 8, 14", E="32", F="128", G="512"),
        44: dict(B="C1 · L20, 24, 28,\n32, 36"),
        46: dict(D="分页 · 稀疏候选", Q="L20 块表 [R,2048] 候选宽 ≤ 16384"),
        50: dict(B="主模型 W13", C="384 选 6", E="4608", F="5120", G="48"),
        52: dict(B="草稿 W13", C="128 选 3", E="4608", F="5120", G="16"),
        57: dict(B="整机 BS"),
        58: dict(A="4", B="32", C="24", D="20", G="5", H="[24,64,512]", I="[20,64,512]"),
        67: dict(A=("110K 输入 112640，160 条命中 104704、40 条命中 104960。每条新增 7936 或 7680 行。"
                    if mx else "每条新增 token 4K → 512 / 256 · 64K → 4608 / 4352")),
    }
    for i, (op, n, k, groups) in enumerate([
            ("attn.wqkv_a", 1792, 5120, 1), ("attn.wq_b", 32768, 1280, 1),
            ("attn.wo_a", 1024, 4096, 8), ("attn.wo_b", 5120, 8192, 1),
            ("indexer.wq_b", 4096, 1280, 1), ("draft.attn.wq_a", 1280, 5120, 1),
            ("draft.attn.wkv", 512, 5120, 1), ("draft.main_proj", 5120, 15360, 1),
            ("shared.down_proj", 5120, 2304, 1), ("lm_head", 16160, 5120, 8),
            ("mlp.gate", 384, 5120, 1), ("draft.mlp.gate", 128, 5120, 1),
            ("compressor.wkv_gate", 1024, 5120, 1), ("compressor.wkv", 512, 5120, 1),
            ("indexer.weights_proj", 32, 5120, 1), ("indexer.wk", 128, 512, 1),
            ("mHC · 混合系数", 24, 20480, 1)], 10):
        rows[i] = dict(B=op, E=str(n), F=str(k), G=str(groups))
    for i, path in enumerate(["L0–1 · 滑窗", "L2–19 · 滑窗 + C2", "L20–39 · 滑窗 + C1", "草稿 L0–2 · 滑窗"], 36):
        rows[i] = dict(A="D" if i == 39 else "P / V", B=path, D="D 20" if i == 39 else "P 4096\nV 24",
                       E="64", F="1", G="512", H="[R,64,512]", I="BF16", J="滑窗 [L,1,512]",
                       K="NoPE FP8\nRoPE BF16", L="SWA 256\nC2 128\nC1 256",
                       M="[R,192]" if i == 39 else "[R,128]", N="[R,512]")
    return rows


class SizesV41(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", PATH))

    def test_per_dp_and_draft_roles(self):
        parsed = list(cases(table(), "ds_channel_fp8"))
        self.assertEqual(len(parsed), 34)
        selected = {c["module"]: c for c in parsed if c["phase"] != "prefill" and c["input_len"] == 65536}
        self.assertEqual(selected["v41_C2"]["logical_shapes"], [[24, 64, 512], [66048, 1, 512], [33024, 1, 512]])
        self.assertEqual(selected["v41_C1_reuse"]["logical_layer"], 24)
        draft = selected["dspark_body_0"]
        self.assertEqual((draft["batch"], draft["q_len"], draft["window_index_shape"]), (4, 5, [20, 192]))
        short = [c for c in parsed if c["input_len"] == 4096 and c["module"] == "v41_SWA"
                 and c["phase"] == "prefill"]
        self.assertEqual([sum(c["query_lens"]) for c in short], [4096, 512, 256])
        self.assertTrue(all(p + q == 4096 for p, q in zip(short[0]["prefix_lens"], short[0]["query_lens"])))

    def test_native_configs_and_mixed_page_hits(self):
        parsed = list(cases(table(True), "ds_mxfp4"))
        tails = [c for c in parsed if c.get("chunk_kind") == "tail" and c["module"] == "v41_C2"]
        self.assertEqual([c["q_len"] for c in tails], [3840, 3584])
        for record in parsed:
            c = _normalize(record, "v4", "ds_mxfp4", "DeepSeek", 0, {})
            c.update(max_context=114000, max_tokens=114000 * c["batch"],
                     max_queries=c["q_tokens"], max_requests=c["batch"])
            c["native"] = v4.resolve(c)
            self.assertNotIn("reason", c["native"])
            cfg = _config(c)
            opts = _server_options(c, "dsv4", 13, "local")
            self.assertEqual(cfg["model_type"], "deepseek_v41")
            self.assertEqual(cfg["kv_source_layer_ids"], [0] if c["v41_config"]["ratio"] else [])
            self.assertEqual(cfg["num_experts_per_tok"], 3 if c["phase"] == "dspark" else 6)
            self.assertEqual(cfg["q_lora_rank"], 1280)
            self.assertEqual(cfg["index_n_heads"], 32)
            self.assertEqual(opts["tp_size"], 1)
            self.assertFalse(opts["enable_decoder_swa_bounded_replay"])
            if c["phase"] == "dspark":
                self.assertEqual(c["native"]["num_target_layers"], 3)
                self.assertEqual(opts["speculative_num_draft_tokens"], 6)
            self.assertGreater(v4_cache.cache_bytes(c, 114176), 0)

    def test_reject_inconsistent_geometry(self):
        for row, col, value in [(58, "I", "[4,64,512]"), (38, "N", "[R,1024]"), (37, "I", "FP32"),
                                (67, "A", "110K 输入 112640，1 条命中 104704。每条新增 7936 或 7680 行")]:
            data = table(True)
            data[row][col] = value
            with self.assertRaises(WorkbookError):
                list(cases(data, "ds_mxfp4"))

    def test_cache_layout_and_ring_ownership(self):
        for ratio in (1, 2):
            pool = Mock(compression_ratios=[ratio])
            pool.get_index_k_page_size.return_value = 64
            pool.low_ratio_index_k_is_split.return_value = False
            _, _, page, dim, writer = list(v4_cache._buffers(pool))[-1]
            self.assertEqual((page, dim, writer), (64, 128, pool.set_index_k_fp4))
            pool.get_index_k_page_size.assert_called_once_with(ratio)
            self.assertEqual(len(list(v4_cache._states(pool))), ratio - 1)
            pool.low_ratio_index_k_is_split.return_value = True
            self.assertEqual([b[0] for b in v4_cache._buffers(pool)][-2:], ["index_payload", "index_scale"])

    def test_native_candidate_handoff_restores_cache_and_inputs(self):
        indexer = NS(is_candidate_source=True, uses_candidates=False)
        model = NS(layer=NS(self_attn=NS(indexer=indexer)), observed={"inputs": 1}, inputs={}, reset_inputs=Mock())
        published = object()
        runner = NS(model=model, attn_backend=NS(forward_metadata=NS(candidate_metadata=published)))
        def forward(batch):
            self.assertTrue(indexer.is_candidate_source)
            model.observed["attention"] = "warmup"
        runner.forward = forward
        torch = Mock()
        torch.random.fork_rng.return_value = nullcontext()
        buf = Mock()
        with patch.dict(sys.modules, {"torch": torch}):
            v4.prepare_candidates(runner, NS(), [(buf, "pages", "copy")])
        self.assertIs(model.inputs["candidate_metadata"], published)
        self.assertTrue(indexer.uses_candidates)
        self.assertNotIn("attention", model.observed)
        model.reset_inputs.assert_called_once()
        buf.index_copy_.assert_called_once_with(0, "pages", "copy")

    def test_platform_mhc_calls_original_layer_with_candidate_table(self):
        backend = NS(forward_metadata=NS())
        layer = NS(hc_pre_from_prev_sublayer=True, hc_cfg="config", forward_hc_pre_from_prev=Mock())
        layer.forward_hc_pre_from_prev.return_value.materialized.return_value.residual = "out"
        inputs = dict(hidden_states="hc", prev_pre="mix", candidate_metadata="published")
        batch = NS(input_ids=[1])
        with patch.dict(sys.modules, {
            "sglang.srt.model_executor.forward_context": NS(get_attn_backend=lambda: backend),
            "sglang.srt.models.deepseek_v4_mhc": NS(HcState=lambda x, pre: (x, pre)),
        }):
            self.assertEqual(v4.invoke(layer, inputs, "pos", batch), "out")
        self.assertEqual(backend.forward_metadata.candidate_metadata, "published")
        self.assertEqual(layer.forward_hc_pre_from_prev.call_args.kwargs["state"], ("hc", "mix"))
        self.assertIn("candidate_metadata", inputs)

    def test_hcu_triton_low_ratio_page_shapes(self):
        def cache(width):
            return NS(shape=(64, width, 1, 584), ndim=4, element_size=lambda: 1,
                      stride=lambda i: (width * 584, 584, 584, 1)[i])

        pool = NS(page_size=256, swa_page_size=256)
        inputs = dict(q=NS(ndim=4, shape=(24, 1, 64, 512)), is_fp8_kvcache=True, head_dim_v=512,
                      k_cache=cache(256), indices=NS(ndim=3, shape=(24, 1, 128)),
                      extra_indices_in_kvcache=NS(ndim=3, shape=(24, 1, 512)))
        for ratio in (1, 2):
            v4._check_triton_inputs(dict(inputs, extra_k_cache=cache(256 // ratio)), ratio, pool)
            with self.assertRaises(NotImplementedError):
                v4._check_triton_inputs(dict(inputs, extra_k_cache=cache(64)), ratio, pool)
