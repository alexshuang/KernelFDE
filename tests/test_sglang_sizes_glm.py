"""Compact GLM-5.3 sheet, native decoder roles and DSA input handoffs."""

from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets")]
try:
    from module_models import glm_dsa, other
    from module_sizes import _normalize
    from module_workbook import WorkbookError
    from sizes_glm import cases
finally:
    del sys.path[:2]


def _rows():
    rows = {
        3: dict(C="原生-Block-FP8", D="16K/1K"),
        4: dict(C="原生-Block-FP8", D="110K/1K"),
        5: dict(A="部署 TP8 / Attention DP8 / EP8 · EAGLE 5 步，Top1，6 个验证位置 · chunk 32768，每 DP 4096"),
        6: dict(A="场景 模拟接收长度 3.7"),
        17: dict(A="L0–2 为稠密 FFN。L3–77 和草稿层使用 MoE。"),
        20: dict(A="P / V", B="mlp.gate", E="256", Q="256 选 8"),
        47: dict(A="同一层的 4096 行查询，每次传入拼接后的 217728 行 K。"),
        48: dict(A="主模型 L0、1、2 及 L6 起每隔 4 层重新计算索引，其余层复用。草稿 D 复用索引"),
        52: dict(B="W2 · down", F="2048", G="32"),
        61: dict(A="每 DP · b"),
        75: dict(A="显存比例 0.94，每卡 KV 上限 397312"),
    }
    for i, name, e, f in [
        (11, "eh_proj", 6144, 12288), (12, "attn.fused_qkv_a_proj_with_mqa", 2624, 6144),
        (13, "attn.indexer.wk_weights_proj", 160, 6144), (14, "attn.indexer.wq_b", 4096, 2048),
        (15, "attn.o_proj", 6144, 16384), (16, "attn.q_b_proj", 16384, 2048),
        (18, "mlp.down_proj", 6144, 1536), (22, "mlp.shared_experts.down_proj", 6144, 2048),
        (26, "attn.w_kc", 512, 192), (27, "attn.w_vc", 256, 512),
    ]:
        rows[i] = dict(B=name, E=str(e), F=str(f), G="64")
    chunks = ["512,1024,1536,2048,2560,2688,3072,3456,4096", "256,1536,2816,4096"]
    rows[71] = dict(A=f"16K 输入 16384，命中 15232，新增 1152，输出 1024。行数 {chunks[0]}")
    rows[72] = dict(A=f"110K 输入 112640，命中 104768，新增 7872，输出 1024。行数 {chunks[1]}")
    sizes = [4, 8, 12, 16, 20, 24, 32]
    for i, b in enumerate(sizes, 62):
        rows[i] = dict(A=str(b), B=str(b * 8), C=str(b * 6), D=str(b), E=str(b * 6),
                       F="4", G="5", K="1", L="1" if b <= 12 else "")
    for i, stage in enumerate(("P", "P′", "V", "D", "E"), 31):
        values = (f"16K：{chunks[0]}\n110K：{chunks[1]}" if stage.startswith("P")
                  else ", ".join(str(b if stage == "D" else 6 * b) for b in sizes))
        rows[i] = dict(A=stage, B="主模型" if stage in ("P", "V") else "草稿",
                       C="flash_mla_with_\nkvcache", D=values, E="64", F="1", G="576\n512",
                       H="[R,1,64,576]", I="BF16 / BF16", J="[6209,64,1,656]\nFP8 E4M3fn 视图",
                       K="NoPE E4M3\nRoPE BF16", L="512 + 16 + 128 B", M="[R,1,2048]\nINT32",
                       N="[R]\nINT32", O="4 × FP32 / 槽", P="[R,1,64,512]",
                       Q="16K · 15233–17300\n110K · 104769–113600")
    for i, stage in enumerate(("P", "P′", "V", "E")):
        for j, label in enumerate(("16K", "110K")):
            rows[39 + i * 2 + j] = dict(A=f"{stage} · {label}", C="fp8_mqa_logits",
                                         E="32", F="128", G="2048")
    return rows


class GLMSizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        groups = {}
        cls.records = [_normalize(x, "glm", "glm_5_3", "GLM", 0, groups)
                       for x in cases(_rows(), "glm_5_3")]

    def test_stage_specific_rows(self):
        self.assertEqual(len(self.records), 102)
        self.assertEqual(len({c["id"] for c in self.records}), 102)
        self.assertEqual(len({c["group"] for c in self.records}), 18)
        p = [c for c in self.records if c["phase"] == "prefill"]
        d = [c for c in self.records if c["phase"] != "prefill"]
        self.assertEqual(len({(c["row"], c["input_len"], c["q_tokens"]) for c in p}), 26)
        self.assertEqual(len({(c["row"], c["input_len"], c["batch"]) for c in d}), 30)
        self.assertFalse(any(c["input_len"] == 112640 and c["batch"] > 12 for c in d))
        check = {c["source_stage"]: c for c in d if c["input_len"] == 16384 and c["batch"] == 8}
        self.assertEqual([check[s]["q_tokens"] for s in "VDE"], [48, 8, 48])
        draft = check["D"]
        self.assertEqual((draft["substeps"], draft["draft_tokens"], draft["accept_length"]), (4, 5, 3.7))
        self.assertTrue({34, 48, 63} <= set(draft["source_rows"]))
        self.assertEqual(draft["logical_shapes"], [[8, 1, 64, 576], [6209, 64, 1, 656], [8, 1, 2048], [8]])
        self.assertEqual(draft["history_len"], 16896)
        long = next(c for c in p if c["input_len"] == 112640 and c["q_tokens"] == 4096)
        self.assertEqual(long["query_lens"], [3776, 320])
        self.assertEqual(long["prefix_lens"], [108864, 104768])
        self.assertIn(47, long["source_rows"])

    def test_native_configuration(self):
        for c in self.records:
            native = other.resolve(c)
            self.assertNotIn("reason", native)
            self.assertEqual(native["class_name"], "DeepseekV2DecoderLayer")
            p = native["params"]
            self.assertEqual(p["index_topk_pattern"], {0: "FF", 3: "SS", 6: "FS"}[c["logical_layer"]])
            draft = c["source_stage"] in ("P′", "D", "E")
            self.assertEqual(p["architectures"][0].endswith("NextN"), draft)
            self.assertEqual(c["index_strategy"] == "reuse", c["logical_layer"] == 3 or c["source_stage"] == "D")
            self.assertEqual((p["index_n_heads"], p["index_head_dim"], p["index_topk"]), (32, 128, 2048))
            self.assertEqual(p["first_k_dense_replace"], int(c["module"] == "dense_layers"))

    def test_reject_inconsistent_records(self):
        for row, key, value in [(31, "H", "[R,1,8,576]"), (33, "M", "[R,1,656] INT32"),
                                (63, "D", "48"), (75, "A", "显存比例 0.94，每卡 KV 上限 65536")]:
            rows = _rows()
            rows[row][key] = value
            with self.assertRaises(WorkbookError):
                list(cases(rows, "glm_5_3"))

    def test_flash_api_vs_raw_hip_split(self):
        case = next(c for c in self.records if c["row"] == 34 and c["batch"] == 8)

        def t(shape, dtype="bfloat16"):
            return NS(shape=shape, dtype="torch." + dtype, stride=lambda: [1] * len(shape))

        idx = t([8, 1, 2048], "int32")
        flash = glm_dsa._api_inputs("flash_mla_with_kvcache", (), dict(
            q=t([8, 1, 64, 576]), k_cache=t([2222, 64, 1, 656], "float8_e4m3fn"),
            indices=idx, cache_seqlens=t([8], "int32")))
        glm_dsa._check_size_api(case, flash)
        self.assertEqual((flash["source_pages"], flash["runtime_pages"]), (6209, 2222))
        triton = glm_dsa._api_inputs("triton_sparse_mla_decode_splitk", (), dict(
            q_nope=t([8, 64, 512]), q_rope=t([8, 64, 64]), kv=t([9999, 1, 576], "float8_e4m3fnuz"),
            indices=idx))
        glm_dsa._check_size_api(case, triton)
        self.assertEqual(triton["layout"], "split_query_raw_576")
        triton["inputs"]["indices"]["shape"][-1] = 2176
        with self.assertRaisesRegex(NotImplementedError, "indices"):
            glm_dsa._check_size_api(case, triton)

    def test_witness_requires_native_mqa_for_recompute(self):
        case = next(c for c in self.records if c["row"] == 33 and c["module"] == "moe_layers")
        n = case["q_tokens"]
        idx = dict(shape=[n, 2048], dtype="torch.int32")
        indexer = Mock()
        layer = NS(self_attn=NS(indexer=indexer))
        model = NS(layer=layer, observed={"topk_indices": idx})
        runner = NS(model=model, attn_backend=NS(dsa_decode_impl="triton", use_mha=False))
        batch = NS(forward_mode=NS(name="TARGET_VERIFY"), input_ids=NS(numel=lambda: n))
        module = NS(triton_sparse_mla_fwd=lambda **kwargs: None)
        original = module.triton_sparse_mla_fwd

        def t(shape, dtype):
            return NS(shape=shape, dtype="torch." + dtype, stride=lambda: [1] * len(shape))

        with patch.object(glm_dsa, "import_module", return_value=module), \
                glm_dsa.observe(runner, case, {"dsa_decode_backend": "triton"}):
            indexer.register_forward_pre_hook.call_args.args[0](indexer, ())
            module.triton_sparse_mla_fwd(q_nope=t([n, 64, 512], "bfloat16"),
                                         q_rope=t([n, 64, 64], "bfloat16"),
                                         kv=t([32768, 1, 576], "float8_e4m3fn"),
                                         indices=t([n, 1, 2048], "int32"))
            glm_dsa.check_dispatch(runner, case, batch)
            self.assertEqual(model.observed["indexer_calls"], 1)
            self.assertEqual(model.observed["dsa_api"]["entry"], "triton_sparse_mla_fwd")
            with self.assertRaisesRegex(NotImplementedError, "saw 0 MQA calls"):
                glm_dsa.check_dispatch(runner, case, batch)
        self.assertIs(module.triton_sparse_mla_fwd, original)
        indexer.register_forward_pre_hook.return_value.remove.assert_called_once_with()

    @unittest.skipUnless(find_spec("torch"), "CPU PyTorch not installed")
    def test_shared_dsa_input_is_causal_and_stable(self):
        import torch

        layer = NS(forward=lambda prev_topk_indices: None, self_attn=NS(should_run_indexer=lambda prev: False))
        backend = NS(use_fused_topk=True, set_dsa_prefill_impl=lambda b: None,
                     get_topk_transform_method=lambda mode: NS(name=mode))
        table = torch.arange(64, dtype=torch.int32).view(2, 32)
        runner = NS(model=NS(layer=layer), attn_backend=backend, req_to_token_pool=NS(req_to_token=table))
        case = dict(index_topk=4, phase="draft_decode", index_strategy="reuse")
        batch = NS(input_ids=torch.zeros(2), req_pool_indices=torch.tensor([1, 0]), forward_mode="PAGED",
                   spec_info=NS(dsa_topk_indices=None))
        state = NS(from_mtp_carry=lambda b: NS(topk_indices=b.spec_info.dsa_topk_indices))
        with torch.random.fork_rng(devices=[]), patch.dict(sys.modules, {
            "sglang.srt.layers.attention.index_topk_share": NS(IndexTopKShareState=state),
        }):
            for sub in range(4):
                torch.manual_seed(12 + sub)
                step = dict(prefix_lens=[10 + sub, 12 + sub], query_lens=[1, 1], substep=sub)
                glm_dsa.prepare_batch(NS(torch=torch), runner, case, batch, step)
                idx = glm_dsa.carried_indices(case, batch)
                if not sub:
                    first = idx.clone()
                self.assertTrue(torch.equal(idx, first))
                self.assertTrue((idx[:, 1:] > idx[:, :-1]).all())
                self.assertTrue((idx[0] >= 32).all() and (idx[0] < 42).all() and (idx[1] < 12).all())
                self.assertEqual(idx.dtype, torch.int32)
            case["phase"] = "prefill"
            batch.forward_mode = "RAGGED"
            glm_dsa.prepare_batch(NS(torch=torch), runner, case, batch, step)
            self.assertEqual(batch.xlsx_index_layout, "packed_offsets")
            self.assertTrue((glm_dsa.carried_indices(case, batch)[1] >= 14).all())
