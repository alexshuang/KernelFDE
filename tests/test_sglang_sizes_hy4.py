"""Offline checks for the HY4 size tab and its native one-layer handoff."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets")]
try:
    from module_models import hy4
    from module_sizes import _normalize
    from module_workbook import WorkbookError
    from sizes_hy4 import cases
finally:
    del sys.path[:2]


def _rows():
    rows = {
        1: dict(B="HY4", C="原生-Block-FP8", D="122K/1K"),
        2: dict(A="Prefill 用 CP8 × EP8，chunk 1,536 tokens，单卡满块 192 行。"
                  "Decode 用 DP8 × EP8，DFly 每轮 5 个 draft tokens。两组均为 TP1。"),
        3: dict(A="前缀 平均命中 118,656。DFly 合成接受长度 4.129"),
        4: dict(A="KV Cache 输入 124,928 tokens，页长 64。"),
        5: dict(C="sm90_fp8_fp4_mega_moe_impl", K="[6144,2048]"),
        6: dict(B="非分页 · 21 层", C="sm90_fp8_mqa_logits", H="[192,32,128]"),
        7: dict(B="mlp.gate", J="[256,6144]", Q="256 选 8"),
        35: dict(M="Target indices INT32", N="DFly indices INT32", H="Q shape BF16"),
    }
    for i, (key, shape) in enumerate([
        ("attn.fused_qkv_a_proj", [2624, 6144]), ("attn.q_b_proj", [16384, 2048]),
        ("attn.q_nope × W_UK_T", [64, 192, 512]), ("attn.latent × W_UV", [64, 512, 256]),
        ("attn.linear_gate", [16384, 6144]), ("attn.o_proj", [6144, 16384]),
        ("indexer.wk + weights", [160, 6144]), ("indexer.wq_b", [4096, 2048]),
        ("shared.down_proj", [6144, 2048]), ("dense.down_proj", [6144, 18432]),
    ], 11):
        rows[i] = dict(B=key, J=str(shape))
    common = dict(B="Target L0–77", G="64", J="[64,1,656]", K="FP8 E4M3 RoPE BF16")
    for n, kind, size in [(36, "满块", 192), (37, "尾块", 16)]:
        rows[n] = dict(common, A=f"Prefill {kind}", C="flash_mla_sparse_fwd", F=str(size),
                       H=f"[{size},64,576]", L="BF16 workspace [1,576]",
                       M=f"[{size},1,2048]", P=f"[{size},64,512]")
    for n, bs in [(38, 1), (39, 32)]:
        rows[n] = dict(common, A="Decode", B="Target L0–77 DFly D0–4",
                       C="flash_mla_with_kvcache", D=str(bs), E=str(8 * bs), F=str(6 * bs),
                       H=f"[{bs},6,64,576]", L="uint8 [64,1,656]", M=f"[{bs},6,2048]",
                       N=f"[{bs},6,2176]", P=f"[{bs},6,64,512]")
    return rows


def _sample(layer=2):
    record = list(cases(_rows(), "hy4"))[6 + layer]
    c = _normalize(record, "hy4", "hy4", "HY4", 0, {})
    c["native"] = hy4.resolve(c)
    return c


class HY4SizeTests(unittest.TestCase):
    def test_attention_rows_and_independent_draft(self):
        selected = list(cases(_rows(), "hy4"))
        self.assertEqual(len(selected), 14)
        self.assertEqual([x["q_len"] for x in selected[:6]], [192] * 3 + [16] * 3)
        self.assertEqual(selected[0]["prefix_lens"], [118656])
        self.assertEqual(selected[3]["prefix_lens"], [124912])
        self.assertEqual(selected[0]["logical_shapes"][1], [1, 576])
        self.assertEqual(selected[0]["dtype_cell"], "H35")
        self.assertEqual(selected[0]["parallel"]["cp"], 8)
        self.assertEqual(selected[-2]["parallel"]["dp"], 8)
        self.assertEqual(selected[-2]["logical_shapes"][0], [32, 6, 64, 576])
        self.assertEqual(selected[-2]["kv_len"], 2048)
        self.assertEqual(selected[-2]["history_len"], 125440)
        self.assertEqual(selected[-2]["accept_length"], 4.129)
        self.assertEqual(selected[-1]["kv_len"], 2176)
        self.assertIn("DFly", selected[-1]["unsupported_reason"])
        with self.assertRaisesRegex(ValueError, "DFly"):
            hy4.resolve(selected[-1])

    def test_reject_contradictory_projection_or_page(self):
        for row, field, wrong in ((16, "J", "[6144,8192]"), (38, "J", "[64,1,576]"),
                                  (38, "N", "[1,6,2048]"), (37, "F", "192")):
            rows = _rows()
            rows[row][field] = wrong
            with self.subTest(row=row), self.assertRaises(WorkbookError):
                list(cases(rows, "hy4"))

    def test_layer_schedule_and_implicit_dsa_selection(self):
        for i, mlp, indexer in ((0, "dense", "full"), (1, "sparse", "full"), (2, "sparse", "shared")):
            case = _sample(i)
            config = hy4.model_config(case)
            self.assertEqual(case["native"]["class_name"], "HYV4DecoderLayer")
            self.assertEqual(config["mlp_layer_types"], [mlp])
            self.assertEqual(config["indexer_types"], [indexer])
            self.assertEqual(config["q_lora_rank"], 2048)
            self.assertEqual(config["index_n_heads"], 32)
            self.assertEqual(config["v_head_dim"], 256)
            opts = {"attention_backend": "dsa"}
            hy4.options(case, opts)
            self.assertEqual(opts, {"attention_backend": "dsa", "page_size": 64})
        with self.assertRaisesRegex(NotImplementedError, "sink"):
            hy4.options(dict(case, dsa_decode_backend="triton"), opts)
        names = {t["function"] for t in hy4.attention_targets("target_verify")}
        self.assertIn("flash_mla_with_kvcache", names)
        self.assertIn("flash_mla_sparse_fwd", names)
        self.assertEqual(hy4.attention_targets("draft_decode"), [])

    def test_native_constructor_receives_selected_layer_only(self):
        def source(**kwargs):
            self.assertEqual(kwargs["num_hidden_layers"], 78)
            return NS(**kwargs, indexer_types=["full" if not i or i % 4 == 1 else "shared"
                                               for i in range(78)],
                      mlp_layer_types=["dense"] + ["sparse"] * 77,
                      layer_types=["deepseek_sparse_attention"] * 78)

        modules = {"sglang.srt.configs.hy_v4": NS(HYV4Config=source),
                   "sglang.srt.layers.layer_boundary": NS(get_attn_tp_context=Mock())}
        case = dict(_sample(), max_context=125440)
        cls = Mock(return_value=NS(self_attn=NS(skip_topk=True)))
        with patch.dict(sys.modules, modules):
            hy4.build(cls, case, None, "model.layers.0")
        config = cls.call_args.kwargs["config"]
        self.assertEqual(config.indexer_types, ["shared"])
        self.assertEqual(config.num_hidden_layers, 1)
        self.assertEqual(cls.call_args.kwargs["layer_id"], 0)
        self.assertEqual(config.first_k_dense_replace, 0)

    def test_invocation_preserves_ihc_and_clears_residual(self):
        residual, batch, pos, topk = Mock(), object(), object(), object()
        inputs = dict(hidden_states=object(), zero_allocator=object(), prev_topk_indices=topk)
        layer = Mock(return_value=("wide", None))
        with patch.dict(sys.modules, {"sglang.srt.layers.layer_boundary.residual": NS(batch=residual)}):
            hy4.invoke(layer, inputs, pos, batch)
            layer.assert_called_once_with(positions=pos, forward_batch=batch, **inputs)
            residual.take_output.assert_called_once_with("wide", batch)
            layer.side_effect = RuntimeError("device failure")
            with self.assertRaisesRegex(RuntimeError, "device failure"):
                hy4.invoke(layer, inputs, pos, batch)
            self.assertEqual(residual.clear.call_count, 2)

    def test_prepare_carries_shared_indices_and_uses_native_input_rank(self):
        torch = Mock(bfloat16="bfloat16")
        torch.randn.side_effect = lambda shape, **kw: NS(shape=shape, dtype=kw["dtype"])
        modules = {"torch": torch, "sglang.srt.utils.common": NS(BumpAllocator=Mock())}
        w = NS(dtype="bfloat16")
        layer = NS(self_attn=NS(w_kc=w, w_vc=w))
        pos = NS(numel=lambda: 6, device="cuda")
        batch = NS(xlsx_prev_topk_indices=NS(shape=[6, 2048]))
        with patch.dict(sys.modules, modules):
            dense = hy4.prepare(layer, _sample(0), pos, batch)
            shared = hy4.prepare(layer, _sample(2), pos, batch)
            self.assertEqual(dense["hidden_states"].shape, [6, 6144])
            self.assertIsNone(dense["prev_topk_indices"])
            self.assertEqual(shared["hidden_states"].shape, [6, 4, 6144])
            self.assertIs(shared["prev_topk_indices"], batch.xlsx_prev_topk_indices)
            batch.xlsx_prev_topk_indices.shape = [6, 2176]
            with self.assertRaisesRegex(RuntimeError, "carried top-k"):
                hy4.prepare(layer, _sample(2), pos, batch)
