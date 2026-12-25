"""HOST-only contract tests for the Qwen native wrapper boundaries."""

from contextlib import nullcontext
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
sys.path.insert(0, str(ASSETS))
try:
    from module_models import qwen
finally:
    sys.path.pop(0)


def op(name, *shapes):
    return dict(op_name=name, input_shapes=list(shapes))


def text_case():
    return dict(model="Qwen3.5-35B-A3B", family="qwen", module="full_attn_moe_layers_decode",
                phase="decode", layout="qkv", hidden_size=2048, q_heads=16, kv_heads=2,
                head_dim=256, v_dim=256, dtype="bfloat16", parallel=dict(attention_tp=1),
                max_context=4608, ops=[op("qkv_proj", [64, 2048], [2048, 9216])])


def draft_case(phase):
    case = text_case()
    case.update(model="Qwen3.5-397B", module="mtp_layer", phase=phase, hidden_size=4096,
                kv_heads=1, parallel=dict(attention_tp=2), ops=[
                    op("embedding_decode", [48], [248320, 4096]),
                    op("mtp_fc", [48, 8192], [8192, 4096]),
                    op("qkv_proj", [48, 4096], [4096, 8704]),
                    op("attn_gate_sigmoid", [48, 4096]),
                    op("fused_moe_gate", [48, 4096], [4096, 512]),
                    op("shared_down_proj", [48, 1024], [1024, 4096]),
                    dict(op_name="moe_gate_scoring", output_shapes=[[48, 10], [48, 10]]),
                    op("moe_down", [63, 4, 1024], [63, 1024, 4096]),
                ])
    return case


class NativeQwen(unittest.TestCase):
    def test_bound_stack_handoff_recreated_on_each_invocation(self):
        class Decoder:
            def forward(self, *, positions, hidden_states, forward_batch):
                self.stream = forward_batch.residual_stream
                return hidden_states

            __call__ = forward

            def modules(self):
                return [self]

        spec = importlib.util.spec_from_file_location("fixture_entry", ASSETS / "module_models/entry.py")
        entry = importlib.util.module_from_spec(spec)
        stack = Mock(return_value=nullcontext())
        batch_api = Mock()
        batch_api.fold.side_effect = lambda hidden, batch: hidden
        batch_api.clear.side_effect = lambda batch: setattr(batch, "residual_stream", None)
        handoff = Mock(side_effect=lambda hidden, skip, update: (hidden, object()))
        modules = {
            "torch": SimpleNamespace(nn=SimpleNamespace(Module=object)),
            "sglang.srt.layers.radix_attention": SimpleNamespace(RadixAttention=str),
            "sglang.srt.layers.layer_boundary": SimpleNamespace(layer_stack=stack),
            "sglang.srt.layers.layer_boundary.residual": SimpleNamespace(batch=batch_api),
            "sglang.srt.layers.layer_boundary.residual.add_norm": SimpleNamespace(PLAIN_ADD="add"),
            "sglang.srt.layers.layer_boundary.residual.stream":
                SimpleNamespace(ResidualStream=SimpleNamespace(from_handoff=handoff)),
        }
        source = dict(layer_stack=True, class_name="Qwen3_5AttentionDecoderLayer")
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(ASSETS)] + sys.path):
            spec.loader.exec_module(entry)
            entry.load_native = lambda _: (Decoder, source)
            entry.adapter_for = lambda _: SimpleNamespace(build=lambda cls, *args: cls(), invoke=qwen.invoke)
            model = entry.EntryClass(SimpleNamespace(workload=dict(family="qwen", native={})))
            stack.assert_called_once_with(final_read=None)
            model.inputs = dict(hidden_states="complete tensor", residual="previous")
            batch = SimpleNamespace()
            self.assertEqual(model._invoke("pos", batch), "complete tensor")
            previous = model.layer.stream
            self.assertEqual(model._invoke("pos", batch), "complete tensor")
            self.assertIsNot(model.layer.stream, previous)
            self.assertIsNone(batch.residual_stream)
            handoff.assert_called_with("complete tensor", "previous", "add")
            self.assertEqual(batch_api.clear.call_count, 2)
            model.adapter.invoke = Mock(side_effect=ValueError("failed forward"))
            with self.assertRaisesRegex(ValueError, "failed forward"):
                model._invoke("pos", batch)
            self.assertIsNone(batch.residual_stream)

    def test_native_text_layer_receives_its_inputs_by_name(self):
        case = text_case()
        case["native"] = qwen.resolve(case)
        self.assertEqual(case["native"]["class_name"], "Qwen3_5AttentionDecoderLayer")
        layer = Mock(return_value=("native_hidden", "native_residual"))
        cls = Mock(return_value=layer)
        conf = SimpleNamespace(Qwen3_5MoeTextConfig=SimpleNamespace)
        with patch.dict(sys.modules, {"sglang.srt.configs.qwen3_5": conf}):
            self.assertIs(qwen.build(cls, case, None, "layer"), layer)
        params = cls.call_args.kwargs
        self.assertEqual(params["layer_id"], 0)
        self.assertEqual(case["native"]["source_layer_id"], 3)
        self.assertEqual(params["config"].num_experts_per_tok, 8)
        self.assertEqual(params["config"].max_position_embeddings, 4608)
        self.assertEqual(params["config"].rope_scaling["rope_type"], "default")
        inputs = dict(hidden_states=object(), residual=object())
        self.assertEqual(qwen.invoke(layer, inputs, "pos", "batch"), "native_hidden")
        layer.assert_called_once_with(positions="pos", forward_batch="batch", **inputs)

    def test_mtp_calls_full_draft_model_and_uses_hidden_capture(self):
        for phase, tokens in [("draft_decode", 48), ("draft_extend", 192)]:
            with self.subTest(phase=phase):
                case = draft_case(phase)
                case["native"] = native = qwen.resolve(case)
                self.assertEqual(native["class_name"], "Qwen3_5ForCausalLMMTP")
                self.assertEqual(native["params"]["num_attention_heads"], 16)
                self.assertEqual(native["params"]["num_key_value_heads"], 1)
                self.assertEqual(native["extra_weight_elements"], 248320 * 4096)
                cls = Mock()
                conf = SimpleNamespace(Qwen3_5MoeTextConfig=SimpleNamespace)
                with patch.dict(sys.modules, {"sglang.srt.configs.qwen3_5": conf}):
                    layer = qwen.build(cls, case, None, "draft")
                self.assertNotIn("layer_id", cls.call_args.kwargs)
                self.assertEqual(cls.call_args.kwargs["config"].vocab_size, 248320)
                self.assertEqual(cls.call_args.kwargs["config"].num_nextn_predict_layers, 1)
                batch = SimpleNamespace(input_ids=object(), spec_info=SimpleNamespace())
                positions = SimpleNamespace(device="cuda", numel=lambda: tokens)
                torch = SimpleNamespace(bfloat16="bf16", randn=Mock(return_value=object()))
                with patch.dict(sys.modules, {"torch": torch}):
                    inputs = qwen.prepare(layer, case, positions, batch)
                torch.randn.assert_called_once_with((tokens, 4096), device="cuda", dtype="bf16")
                self.assertIs(batch.spec_info.hidden_states, inputs["draft_hidden"])
                layer.return_value = SimpleNamespace(hidden_states="hidden", next_token_logits="logits")
                self.assertEqual(qwen.invoke(layer, inputs, positions, batch), "hidden")
                layer.assert_called_once_with(input_ids=batch.input_ids, positions=positions, forward_batch=batch)
                layer.return_value.hidden_states = None
                with self.assertRaisesRegex(RuntimeError, "hidden capture"):
                    qwen.invoke(layer, inputs, positions, batch)

    def test_reject_ambiguous_or_incompatible_layers(self):
        for changes in (dict(model="Unknown"), dict(module="linear_attn_moe_layers_decode"),
                        dict(q_heads=8), dict(ops=[op("qkv_proj", [64, 2048], [2048, 5120])])):
            with self.subTest(changes=changes):
                self.assertIn("reason", qwen.resolve({**text_case(), **changes}))
        draft = draft_case("draft_decode")
        draft["ops"].pop(0)
        self.assertIn("embedding", qwen.resolve(draft)["reason"])

    def test_vision_and_text_have_distinct_native_classes(self):
        case = dict(model="Qwen3-VL-8B", phase="prefill", layout="qkv", family="vision",
                    module="vision_blocks", batch=29, hidden_size=1152, q_len=784, kv_len=784,
                    head_dim=72, v_dim=72, q_heads=16, kv_heads=16, dtype="bfloat16",
                    kv_dtype="bfloat16", ops=[op("vit_mlp_fc1", [22736, 1152], [1152, 4304])])
        case["native"] = qwen.resolve(case)
        self.assertEqual(case["native"]["class_name"], "Qwen3_VisionBlock")
        self.assertEqual(case["native"]["grid_side"], 28)
        cls = Mock()
        block = qwen.build(cls, case, None, "vision")
        self.assertEqual(cls.call_args.kwargs["head_size"], 72)
        x = Mock(shape=(22736, 1152), device="cuda", dtype="bf16")
        torch = MagicMock()
        torch.randn.return_value = x
        encoder = Mock()
        encoder.rot_pos_emb.return_value = ("cos", "sin")
        vl = SimpleNamespace(Qwen3VLMoeVisionModel=encoder, get_rope=Mock(),
                             prepare_vision_attention_metadata=Mock())
        positions = SimpleNamespace(numel=lambda: 22736, device="cuda")
        with patch.dict(sys.modules, {"torch": torch, "sglang.srt.models.qwen3_vl": vl}):
            inputs = qwen.prepare(block, case, positions, None)
        self.assertEqual(encoder.rot_pos_emb.call_args.args[1], [[1, 28, 28]] * 29)
        self.assertEqual(inputs["rotary_pos_emb_cos"], "cos")
        self.assertEqual(inputs["rotary_pos_emb_sin"], "sin")
        x.unsqueeze.assert_called_once_with(1)
        vl.prepare_vision_attention_metadata.assert_called_once_with(
            inputs["cu_seqlens"], device="cuda", max_seqlen=784)
        self.assertIs(qwen.invoke(block, inputs, None, None), block.return_value.squeeze.return_value)
        block.assert_called_once_with(**inputs)
        block.return_value.squeeze.assert_called_once_with(1)
        self.assertIn("reason", qwen.resolve({**case, "kv_len": 392}))
        case.update(family="qwen", module="dense_layers_prefill", hidden_size=4096,
                    head_dim=128, v_dim=128, q_heads=32, kv_heads=8,
                    ops=[op("mlp_down_proj", [6656, 12288], [12288, 4096])])
        self.assertEqual(qwen.resolve(case)["class_name"], "Qwen3DecoderLayer")
