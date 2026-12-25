"""Host contracts for native HYV3, Kimi and GLM module selection."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
sys.path.insert(0, str(ASSETS))
try:
    from module_models import other
finally:
    sys.path.pop(0)


def weight(name, rows, columns):
    return dict(op_name=name, input_shapes=[[16, rows], [rows, columns]])


def hy3(module="dense_layers_decode"):
    ops = [weight("qkv_proj", 4096, 10240), weight("o_proj", 8192, 4096),
           dict(op_name="q_norm", input_shapes=[[1024, 128], [128]])]
    if "moe" in module:
        ops.extend([weight("fused_moe_gate", 4096, 192), weight("moe_down", 1536, 4096),
                    weight("shared_down_proj", 1536, 4096),
                    dict(op_name="moe_gate_scoring", output_shapes=[[16, 8], [16, 8]])])
    else:
        ops.append(weight("mlp_down_proj", 13312, 4096))
    return dict(family="hy3", model="Hunyuan-V3", module=module, hidden_size=4096,
                head_dim=128, v_dim=128, q_heads=64, kv_heads=8, parallel=dict(tp=16),
                phase="draft_decode" if module == "nextn_moe_layer" else "target_verify",
                dtype="bfloat16", ops=ops, max_context=131584)


def kimi():
    return dict(family="kimi", model="Kimi-2.6", module="dense_layers_prefill",
                phase="prefill", hidden_size=7168, head_dim=576, v_dim=512, q_heads=64,
                kv_heads=1, dtype="bfloat16", parallel=dict(tp=8), max_context=131072,
                ops=[weight("fused_qkv_a_proj", 7168, 2112), weight("q_b_proj", 1536, 12288),
                     weight("o_proj", 8192, 7168), weight("kv_b_proj", 512, 16384),
                     weight("mlp_down_proj", 2304, 7168)])


def fake_torch():
    return SimpleNamespace(bfloat16="bf16", float32="fp32",
                           randn=Mock(return_value=SimpleNamespace(dtype="bf16")),
                           randn_like=Mock(return_value=object()))


class NativeOther(unittest.TestCase):
    def test_deepseek_v2_hidden_and_indices_return(self):
        layer = Mock(return_value=("hidden", "topk_indices"))
        args = dict(hidden_states="input", zero_allocator="zero")
        self.assertEqual(other.invoke(layer, args, "pos", "fb"), "hidden")
        layer.assert_called_once_with(positions="pos", forward_batch="fb", **args)

    def test_hy3_dense_moe_and_nextn_enter_original_layer(self):
        for module, dense, needs_residual in [("dense_layers_decode", 1, False),
                                               ("moe_layers_decode", 0, True),
                                               ("nextn_moe_layer", 0, False)]:
            with self.subTest(module=module):
                case = hy3(module)
                case["native"] = native = other.resolve(case)
                self.assertEqual(native["class_name"], "HYV3DecoderLayer")
                self.assertNotIn("reason", native)
                cls = Mock(return_value=Mock(return_value=("output", "skip")))
                layer = other.build(cls, case, None, "layer")
                config = cls.call_args.kwargs["config"]
                self.assertEqual(config.first_k_dense_replace, dense)
                self.assertEqual(config.num_experts, 0 if dense else 192)
                self.assertTrue(config.use_qk_norm)
                positions = SimpleNamespace(numel=lambda: 16, device="cuda")
                with patch.dict(sys.modules, {"torch": fake_torch()}):
                    args = other.prepare(layer, case, positions, "batch")
                self.assertEqual(args["residual"] is not None, needs_residual)
                self.assertEqual(other.invoke(layer, args, positions, "batch"), "output")
                layer.assert_called_once_with(positions=positions, forward_batch="batch", **args)

    def test_shared_expert_tp_slice_and_rejection(self):
        case = hy3("moe_layers_prefill")
        case.update(phase="prefill", parallel=dict(tp=8))
        shared = next(op for op in case["ops"] if op["op_name"] == "shared_down_proj")
        shared["input_shapes"][1][0] = 192
        native = other.resolve(case)
        self.assertEqual(native["extra_weight_elements"], 3 * 4096 * (1536 - 192))
        case["ops"][0]["input_shapes"][1][1] = 1024
        self.assertIn("qkv_proj", other.resolve(case)["reason"])
        case["module"] = "unmapped_layer"
        self.assertIn("unmapped", other.resolve(case)["reason"])

    def test_kimi_original_mla_loader_and_forward(self):
        case = kimi()
        case["native"] = native = other.resolve(case)
        self.assertEqual(native["class_name"], "DeepseekV2DecoderLayer")
        self.assertEqual(native["params"]["v_head_dim"], 128)
        self.assertEqual(native["params"]["kv_lora_rank"], 512)
        attn = SimpleNamespace(quant_config=None, w_kc=SimpleNamespace(dtype="bf16"),
                               w_vc=SimpleNamespace(dtype="bf16"))
        layer = Mock(return_value=("hidden", "residual", None), self_attn=attn)
        hook = Mock()
        ctx = Mock()
        bump = Mock()
        with patch.dict(sys.modules, {
            "sglang.srt.layers.communicator": SimpleNamespace(get_attn_tp_context=lambda: ctx),
            "sglang.srt.models.deepseek_common.deepseek_weight_loader":
                SimpleNamespace(DeepseekV2WeightLoaderMixin=SimpleNamespace(post_load_weights=hook)),
            "sglang.srt.utils.common": SimpleNamespace(BumpAllocator=bump),
            "torch": fake_torch(),
        }):
            cls = Mock(return_value=layer)
            self.assertIs(other.build(cls, case, None, "prefix"), layer)
            ctx.init_context.assert_called_once_with(1536, is_dsa=False)
            other.post_load_weights(layer, case)
            self.assertEqual(hook.call_args.args[0].model.layers, [layer])
            positions = SimpleNamespace(numel=lambda: 6656, device="cuda")
            batch = SimpleNamespace(can_run_tbo=False)
            args = other.prepare(layer, case, positions, batch)
            self.assertIs(args["zero_allocator"], bump.return_value)
            self.assertEqual(other.invoke(layer, args, positions, batch), "hidden")
            layer.assert_called_once_with(positions=positions, forward_batch=batch, **args)

    def test_kimi_eagle_calls_only_the_parent_bound_mha(self):
        case = kimi()
        case.update(module="eagle3_mha", phase="draft_extend", kv_heads=64, head_dim=128,
                    v_dim=128, eagle_intermediate_size=12288,
                    ops=[weight("eagle3_qkv_proj", 14336, 24576), weight("eagle3_o_proj", 8192, 7168)])
        case["native"] = native = other.resolve(case)
        self.assertEqual(native["class_name"], "LlamaAttention")
        attn = Mock(return_value="attention")
        parent = Mock(return_value=SimpleNamespace(self_attn=attn))
        positions = SimpleNamespace(numel=lambda: 16, device="cuda")
        torch = fake_torch()
        with patch.dict(sys.modules, {
            "sglang.srt.models.llama_eagle3": SimpleNamespace(LlamaDecoderLayer=parent),
            "torch": torch,
        }):
            self.assertIs(other.build(type(attn), case, None, "layer"), attn)
            inputs = other.prepare(attn, case, positions, "fb")
            torch.randn.assert_called_once_with((16, 14336), device="cuda", dtype="bf16")
            self.assertEqual(other.invoke(attn, inputs, positions, "fb"), "attention")
            attn.assert_called_once_with(positions=positions, forward_batch="fb", **inputs)
            with self.assertRaises(NotImplementedError):
                other.build(object, case, None, "layer")

    def test_glm_dsa_never_falls_back_to_dense(self):
        native = other.resolve({"family": "glm", "module": "nextn_moe_layer"})
        self.assertIn("input contract", native["reason"])
        for backend in ("triton", "fa3"):
            self.assertIn("dsa", native["blocked_backends"][backend])
            self.assertIn("topk_indices", native["blocked_backends"][backend])


if __name__ == "__main__":
    unittest.main()
