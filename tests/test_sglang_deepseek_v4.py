"""Host-only contract tests for a single native DAS V4 / DSpark layer."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    from module_models import deepseek_v4 as v4, v4_cache
    import module_sglang


def layer_case(name="v4_hash_CSA_decode", pro=False):
    h, heads, rank, experts, width = (7168, 128, 1536, 384, 3072) if pro else (4096, 64, 1024, 256, 2048)
    stage = name.startswith("dspark")
    phase = "dspark" if stage else "prefill" if name.endswith("_prefill") else "target_verify"
    tokens = 80 if stage else 96
    groups = heads // 8

    def weight(op, *shape):
        return dict(op_name=op, input_shapes=[[tokens, h], list(shape)])

    ops = [
        dict(op_name="hc_pre_attn_fused", input_shapes=[[tokens, 4 * h], [4 * h, 24], [4], [4]]),
        weight("wq_a", h, rank), weight("wq_b", rank, heads * 512), weight("wkv", h, 512),
        weight("wo_a", groups, 4096, 1024), weight("wo_b", groups * 1024, h),
        weight("fused_moe_gate", h, experts), weight("moe_down", 32, width, h),
        weight("shared_down_proj", width // (8 if phase == "prefill" else 1), h),
    ]
    if "hash" in name:
        ops.append(dict(op_name="moe_hash_routing", input_shapes=[[tokens], [129280, 6]],
                        output_shapes=[[tokens, 6]]))
    else:
        ops.append(dict(op_name="moe_gate_scoring", output_shapes=[[tokens, 6]]))
    if "CSA" in name:
        ops += [weight("compressor_wkv_gate", h, 2048), weight("indexer_wq_b", rank, 8192),
                weight("indexer_weights_proj", h, 64),
                dict(op_name="indexer_topk", output_shapes=[[tokens, 1024 if pro else 512]])]
    elif "HCA" in name:
        ops.append(weight("compressor_wkv_gate", h, 1024))
    case = dict(module=name, family="v4", phase=phase, head_dim=512, v_dim=512, hidden_size=h,
                dtype="bfloat16", kv_dtype="fp8_e4m3", q_heads=heads, kv_heads=1, draft_tokens=5,
                max_requests=16, max_queries=tokens, max_context=131584, max_tokens=16 * 131584,
                parallel=dict(tp=8), ops=ops)
    case["native"] = v4.resolve(case)
    return case


class NativeV4(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(ASSETS), *sys.path]))

    def test_layer_config_and_no_shard_contract(self):
        for name, pro, ratio in [("v4_hash_CSA_decode", False, 4), ("v4_hash_HCA_decode", True, 128),
                                 ("v4_moe_CSA_prefill", True, 4), ("v4_hash_SWA_prefill", False, 0),
                                 ("dspark_body_1", False, 0)]:
            with self.subTest(name=name):
                case = layer_case(name, pro)
                self.assertNotIn("reason", case["native"])
                config = json.loads(json.dumps(module_sglang._config(case)))
                self.assertEqual(config["architectures"], ["DeepseekV4ForCausalLM"])
                self.assertEqual(config["compress_ratios"], [ratio])
                self.assertEqual(config["num_hash_layers"], int("hash" in name))
                self.assertEqual(config["num_hidden_layers"], 1)
                self.assertEqual(config["index_topk"], 1024 if pro else 512)
                self.assertEqual(config["hc_mult"], 4)
                self.assertEqual(config["sliding_window"], 128)
                opts = module_sglang._server_options(case, "dsv4", 17, Path("local"))
                self.assertEqual(opts["page_size"], 256)
                self.assertEqual(opts["load_format"], "dummy")
                self.assertTrue(opts["skip_tokenizer_init"])
                if case["phase"] == "prefill":
                    self.assertNotIn("speculative_algorithm", opts)
                else:
                    self.assertEqual(opts["speculative_algorithm"], "DSPARK")
                    self.assertEqual(opts["speculative_num_draft_tokens"], 6)
                    self.assertEqual(opts["speculative_dspark_block_size"], 5)
                    self.assertEqual(opts["model_path"], opts["speculative_draft_model_path"])

    def test_reject_wrong_page_or_inconsistent_compressor(self):
        case = layer_case()
        case["page_size"] = 128
        self.assertIn("page_size=256", v4.resolve(case)["reason"])
        case["page_size"] = 256
        case["module"] = "v4_hash_SWA_decode"
        self.assertIn("compression", v4.resolve(case)["reason"])
        case["module"] = "dspark_body_1"
        self.assertIn("phase", v4.resolve(case)["reason"])

    def test_preserves_stage_and_finalizes_real_native_boundary(self):
        dspark = layer_case("dspark_body_1")
        cls = Mock()
        comm = NS(get_attn_tp_context=Mock())
        with patch.dict(sys.modules, {"sglang.srt.layers.communicator": comm}):
            layer = v4.build(cls, dspark, None, "")
        self.assertEqual(cls.call_args.kwargs["stage_id"], 1)
        self.assertEqual(cls.call_args.kwargs["layer_id"], 0)
        layer.stage_id = 1
        batch = NS(input_ids=object())
        self.assertIs(v4.invoke(layer, {"hidden_states": "x"}, "pos", batch), layer.return_value)
        layer.assert_called_once_with(positions="pos", hidden_states="x", forward_batch=batch)
        main = Mock(spec=["hc_post"], return_value=("x", "skip", "post", "comb"))
        self.assertIs(v4.invoke(main, {"hidden_states": "h"}, "pos", batch), main.hc_post.return_value)
        main.hc_post.assert_called_once_with("x", "skip", "post", "comb")
        self.assertIs(main.call_args.kwargs["input_ids_global"], batch.input_ids)

    def test_platform_dspark_stage_and_cuda_output_handle(self):
        dspark = layer_case("dspark_body_1")
        dspark["native"]["source"] = dict(layer_stack=True)
        comm = NS(get_attn_tp_context=Mock())
        cls = Mock(return_value=Mock(stage_id=1, return_value=("hidden", None)))
        with patch.dict(sys.modules, {"sglang.srt.layers.layer_boundary": comm}):
            stage = v4.build(cls, dspark, None, "")
        self.assertTrue(cls.call_args.kwargs["config"].q_head_norm)
        self.assertFalse(cls.call_args.kwargs["config"].hc_pre_from_prev_sublayer)
        batch = NS(input_ids=object())
        self.assertEqual(v4.invoke(stage, {"hidden_states": "x"}, "pos", batch), "hidden")
        main = Mock(spec=["hc_post"], return_value=object())
        self.assertIs(v4.invoke(main, {"hidden_states": "h"}, "pos", batch), main.return_value)
        main.hc_post.assert_not_called()

    def test_draft_batch_keeps_device_prefix_and_cpu_postwrite(self):
        class CpuLength(int):
            def __add__(self, other):
                return CpuLength(int(self) + other)

            def sum(self):
                return int(self)

        case = layer_case("dspark_body_1")
        batch = NS(spec_info=NS(draft_token_num=5), seq_lens=131579, seq_lens_cpu=CpuLength(131579))
        v4.prepare_batch(None, None, case, batch, dict(prefix_lens=[131579]))
        self.assertEqual((batch.seq_lens, batch.seq_lens_cpu, batch.seq_lens_sum),
                         (131579, 131584, 131584))
        with self.assertRaisesRegex(ValueError, "complete logical history"):
            v4.prepare_batch(None, None, layer_case(), batch,
                             dict(prefix_lens=[122], position_lens=[131578]))

    def test_dsv4_target_verify_uses_dflash_and_native_width_gate(self):
        fake = {
            "sglang.srt.model_executor.forward_batch_info": NS(CaptureHiddenMode=NS(FULL="full")),
            "sglang.srt.speculative.dflash_info": NS(DFlashVerifyInput=NS),
        }
        batch = NS(input_ids=object(), positions=object(), seq_lens_cpu=[131578], seq_lens_sum=131578)
        runner = NS(attn_backend=NS(make_forward_metadata_from_raw_verify=object()))
        with patch.dict(sys.modules, fake):
            v4.prepare_batch(None, runner, layer_case(), batch, dict(prefix_lens=[131578]))
        self.assertEqual(batch.spec_info.draft_token_num, 6)
        self.assertEqual(batch.capture_hidden_mode, "full")
        self.assertIs(batch.spec_info.draft_token, batch.input_ids)
        self.assertIs(batch.spec_info.live_seq_lens_cpu, batch.seq_lens_cpu)
        self.assertEqual(batch.seq_lens_sum, 131578)

    def test_fused_swa_placeholder_is_not_a_kv_input(self):
        backend = type("DeepseekV4AttnBackend", (), {})()
        backend.forward = Mock(return_value="actual")
        backend.is_dspark_draft = False
        pool = NS(sliding_window=128, compression_ratios=[4])
        runner = NS(attn_backend=backend, model=NS(observed={}), token_to_kv_pool=pool,
                    page_size=256, prefill_attention_backend_str="dsv4", decode_attention_backend_str="dsv4",
                    spec_algorithm=NS(is_dspark=lambda: True), server_args=NS(speculative_num_draft_tokens=6))
        fake = {
            "module_models.entry": NS(describe_tensor=lambda x: x.shape if x else None),
            "sglang.srt.mem_cache.deepseek_v4_memory_pool": NS(DeepSeekV4TokenToKVPool=NS),
        }
        with patch.dict(sys.modules, fake):
            v4.validate(runner, layer_case(), {})
        q = NS(ndim=3, shape=[2, 64, 512])
        for k in (q, NS(ndim=3, shape=[2, 16, 512]), NS(ndim=2, shape=[2, 512])):
            runner.model.observed.clear()
            self.assertEqual(backend.forward(q=q, k=k, v=k, compress_ratio=4, save_kv_cache=False), "actual")
            self.assertEqual(runner.model.observed["kv_placeholder"], k.ndim == 3)
            self.assertEqual(runner.model.observed["attention"][1], None if k.ndim == 3 else k.shape)

    def test_registration_restored_on_load_error(self):
        arch = "DeepseekV4ForCausalLM"
        registry, wrapper = NS(models={arch: object()}), object()
        previous = registry.models[arch]

        class Runner:
            def init_attention_backends(self):
                return self.is_draft_worker, self.draft_attention_backend

        bench = NS(ModelRunner=Runner)
        fake = {
            "sglang.srt.models.registry": NS(ModelRegistry=registry),
            "sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state":
                NS(SpecAuxHiddenStateConfig=NS),
            "sglang.srt.environ": NS(envs=NS(SGLANG_DSV4_FP4_EXPERTS=NS(override=nullcontext))),
        }
        with patch.dict(sys.modules, fake):
            with self.assertRaisesRegex(ValueError, "test abort"):
                with v4.loading(bench, layer_case("dspark_body_2"), wrapper):
                    self.assertIs(registry.models[arch], wrapper)
                    worker = bench.ModelRunner()
                    worker.init_spec_aux_hidden_state()
                    self.assertEqual(worker.init_attention_backends(), (True, "dsv4"))
                    raise ValueError("test abort")
        self.assertIs(bench.ModelRunner, Runner)
        self.assertIs(registry.models[arch], previous)

    def test_live_tail_aligned_and_bounded(self):
        for prefix in (0, 128, 129, 384, 385, 4097, 131578):
            for query in (5, 6, 6656):
                tail = v4_cache._tail(prefix, query, 256)
                self.assertGreaterEqual(tail, query + min(prefix, 128))
                self.assertLess(tail, query + 128 + 256)
                self.assertEqual((prefix + query - tail) % 256, 0)
        costs = [v4.cache_bytes(layer_case(f"v4_hash_{kind}_decode"), 131584 * 16 + 256)
                 for kind in ("SWA", "HCA", "CSA")]
        self.assertLess(costs[0], costs[1])
        self.assertLess(costs[1], costs[2])

    def test_full_rows_use_allocator_with_separate_swa_tail(self):
        table, allocator = MagicMock(), Mock()
        table.shape = (4, 132000)
        pool = Mock(req_to_token=table)
        pool.alloc.return_value = [1, 2]
        allocator.alloc_extend_swa_tail.side_effect = [range(131584), range(512)]
        torch = Mock()
        torch.cat.side_effect = lambda chunks: [x for group in chunks for x in group]
        bench = NS(torch=torch, SamplingParams=NS, Req=NS)
        runner = NS(req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
                    device="fake", page_size=256)
        rows, output = v4.requests(bench, runner, [131578, 506], [6, 6])
        self.assertEqual(rows, [1, 2])
        self.assertEqual(output, [*range(131578, 131584), *range(506, 512)])
        alloc = [call.kwargs for call in allocator.alloc_extend_swa_tail.call_args_list]
        self.assertEqual([a["extend_num_tokens"] for a in alloc], [131584, 512])
        self.assertEqual([a["swa_tail_len"] for a in alloc], [256, 256])
        self.assertEqual([len(c.args[1]) for c in table.__setitem__.call_args_list], [131584, 512])

    def test_cache_writes_use_das_packers_and_skip_page_zero(self):
        def buf(shape):
            return NS(shape=shape, stride=lambda: [shape[1], 1], ndim=2,
                      device="fake", dtype="uint8")

        pool = Mock(compression_ratios=[4], swa_kv_pool=NS(page_size=256),
                    c4_indexer_kv_pool=NS(use_int8_index_k_cache=False, use_fp4_indexer=False))
        pool.get_swa_raw_buffer.return_value = buf([3, 149760])
        pool.get_extra_key_buffer.return_value = buf([3, 37440])
        pool.get_index_k_with_scale_buffer.return_value = buf([3, 8448])
        pool.get_extra_key_page_size.return_value = pool.get_index_k_page_size.return_value = 64
        state = NS(online=False, ring_size=16, kv_score_buffer=MagicMock())
        pool.get_attention_compress_states.return_value = state
        pool.get_indexer_compress_states.return_value = state
        torch = Mock()
        torch.arange.side_effect = lambda a, b, **kwargs: range(a, b)
        torch.randn.side_effect = lambda shape, **kwargs: shape
        names = [d["name"] for d in v4.init_cache(torch, NS(token_to_kv_pool=pool), layer_case())]
        self.assertEqual(names, ["swa", "compressed", "index", "compressor", "indexer_compressor"])
        pool.set_swa_key_buffer_radix_fused.assert_called_once_with(0, range(256, 768), (512, 512))
        pool.set_extra_key_buffer_fused.assert_called_once_with(0, range(64, 192), (128, 512))
        pool.set_index_k_fused.assert_called_once_with(0, range(64, 192), (128, 128))

    def test_backend_candidates_are_leaf_calls(self):
        for phase in ("dspark", "target_verify", "prefill"):
            targets = v4.attention_targets(phase)
            symbols = {target["function"] for target in targets}
            self.assertIn("flash_mla_with_kvcache", symbols)
            self.assertEqual("flash_mla_sparse_fwd" in symbols, phase == "prefill")
            self.assertNotIn("decode_attention_fwd", symbols)
            for target in targets:
                self.assertEqual(target["sampling"], "all" if phase == "prefill" else "power_of_2")


if __name__ == "__main__":
    unittest.main()
