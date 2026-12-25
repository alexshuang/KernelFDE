"""Device-free checks of the GLM-5.1 DAS sparse layer and cache boundary."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
sys.path.insert(0, str(ASSETS))
try:
    from module_models import glm_dsa, other
finally:
    sys.path.pop(0)


def glm(phase="target_verify"):
    prefill = phase == "prefill"
    draft = phase.startswith("draft")
    name = "sparse_mla_prefill" if prefill else "sparse_mla_decode"
    width = 6656 if prefill else 1 if draft else 4
    n = width * (1 if prefill else 6)
    module = "nextn_moe_layer" if draft else "dense_layers_" + name.split("_")[-1]

    def weight(op_name, *shape):
        return dict(op_name=op_name, input_shapes=[[n, shape[-2]], list(shape)])

    ops = [weight("fused_qkv_a_proj", 6144, 2624), weight("q_b_proj", 2048, 16384),
           weight("indexer_wq_b", 2048, 4096), weight("indexer_wk", 6144, 128),
           weight("indexers_proj", 6144, 32), weight("q_nope_bmm", 64, 192, 512),
           weight("vb_bmm", 64, 512, 256), weight("o_proj", 16384, 6144),
           dict(op_name=name, input_shapes=[[6, 64, width, 512], [6, 64, width, 64],
                                            [6, 2048, 512], [6, 2048, 64]]),
           dict(op_name="indexer_topk_slice0" if prefill else "indexer_topk",
                input_shapes=[[n, 131584]], output_shapes=[[n, 2048]])]
    if draft:
        ops.extend([weight("fused_moe_gate", 6144, 256), weight("moe_down", 16, 2048, 6144),
                    weight("shared_down_proj", 2048, 6144)])
    else:
        ops.append(weight("mlp_down_proj", 1536 if prefill else 12288, 6144))
    return dict(family="glm", model="GLM-5.1", module=module, phase=phase, op_name=name,
                hidden_size=6144, head_dim=576, v_dim=512, q_heads=64, kv_heads=1,
                kv_dtype="fp8_e4m3", dtype="bfloat16", ops=ops, max_context=131584)


class GlmDsa(unittest.TestCase):
    def test_source_choices_leave_native_defaults_unresolved(self):
        tree = Mock()
        for case in ({}, dict(dsa_prefill_backend=None, dsa_decode_backend=None)):
            before = case.copy()
            glm_dsa.check_source_choices(tree, case)
            self.assertEqual(case, before)
        tree.read_file.assert_not_called()

    def test_legacy_dsa_source_rejects_explicit_triton_before_import(self):
        tree = Mock()
        tree.read_file.side_effect = [ValueError("legacy layout"), b"""
raise RuntimeError("do not import")
DSA_CHOICES = ["flashmla_auto", "flashmla_kv", "tilelang"]
class ServerArgs:
    dsa_prefill_backend: A[str, Arg(choices=DSA_CHOICES)] = None
    dsa_decode_backend: A[str, Arg(choices=DSA_CHOICES)] = None
"""]
        case = dict(dsa_prefill_backend="triton", dsa_decode_backend="triton")
        with self.assertRaises(NotImplementedError) as raised:
            glm_dsa.check_source_choices(tree, case)
        message = str(raised.exception)
        self.assertIn("--dsa-prefill-backend triton", message)
        self.assertIn("--dsa-decode-backend triton", message)
        self.assertIn("Triton DSA decode", message)
        self.assertIn("flashmla_kv", message)
        self.assertEqual(case, dict.fromkeys(glm_dsa.DSA_FIELDS, "triton"))

    def test_source_choices_validate_stages_independently(self):
        tree = Mock()
        tree.read_file.return_value = b"""
class Options:
    dsa_prefill_backend: A[str, Arg(choices=["triton", "triton_sparse_mla"])] = None
    dsa_decode_backend: A[str, Arg(choices=["triton"])] = None
"""
        for case in (dict.fromkeys(glm_dsa.DSA_FIELDS, "triton"),
                     dict(dsa_prefill_backend="triton_sparse_mla"), dict(dsa_decode_backend="triton")):
            before = case.copy()
            glm_dsa.check_source_choices(tree, case)
            self.assertEqual(case, before)
        with self.assertRaisesRegex(NotImplementedError, "--dsa-decode-backend triton_sparse_mla"):
            glm_dsa.check_source_choices(tree, dict(dsa_decode_backend="triton_sparse_mla"))
        tree.read_file.return_value = tree.read_file.return_value.replace(b'["triton"]', b'["flashmla_kv"]')
        with self.assertRaisesRegex(NotImplementedError, "--dsa-decode-backend triton") as raised:
            glm_dsa.check_source_choices(tree, dict.fromkeys(glm_dsa.DSA_FIELDS, "triton"))
        self.assertNotIn("--dsa-prefill-backend", str(raised.exception))

    def test_unreadable_source_cannot_confirm_requested_backend(self):
        tree = Mock()
        tree.read_file.return_value = b"class Options: pass"
        with self.assertRaisesRegex(NotImplementedError, "Cannot verify installed SGLang"):
            glm_dsa.check_source_choices(tree, dict(dsa_decode_backend="triton"))

    def test_all_roles_build_the_native_indexed_layer(self):
        for phase in ("prefill", "target_verify", "draft_decode", "draft_extend"):
            with self.subTest(phase=phase):
                case = glm(phase)
                case["native"] = native = other.resolve(case)
                self.assertNotIn("reason", native)
                self.assertEqual(native["class_name"], "DeepseekV2DecoderLayer")
                self.assertEqual(case["page_size"], 64)
                options = dict(attention_backend="dsa")
                glm_dsa.options(case, options)
                self.assertEqual(options, {"attention_backend": "dsa", "page_size": 64})
                self.assertEqual(glm_dsa.model_config(case)["architectures"], [glm_dsa.ARCH])
                ctx, cls, post = Mock(), Mock(), Mock()
                with patch.dict(sys.modules, {
                    "sglang.srt.layers.communicator": NS(get_attn_tp_context=lambda: ctx),
                    "sglang.srt.models.deepseek_common.deepseek_weight_loader":
                        NS(DeepseekV2WeightLoaderMixin=NS(post_load_weights=post)),
                }):
                    layer = other.build(cls, case, None, "layer")
                    other.post_load_weights(layer, case)
                draft = phase.startswith("draft")
                self.assertEqual(cls.call_args.kwargs["is_nextn"], draft)
                self.assertEqual(post.call_args.kwargs["is_nextn"], draft)
                self.assertIs(post.call_args.args[0].model.decoder, layer)
                config = cls.call_args.kwargs["config"]
                self.assertEqual(config.architectures[0].endswith("NextN"), draft)
                ctx.init_context.assert_called_once_with(2048, is_dsa=True)
                self.assertEqual((config.index_topk, config.index_n_heads, config.index_head_dim),
                                 (2048, 32, 128))
                self.assertEqual((config.qk_nope_head_dim, config.v_head_dim), (192, 256))

    def test_index_shape_and_page_mismatches_are_rejected(self):
        case = glm("prefill")
        case["ops"].append(dict(op_name="indexer_topk_slice1", output_shapes=[[6656, 4096]]))
        self.assertIn("indexer_topk", other.resolve(case)["reason"])
        case = glm()
        case["page_size"] = 32
        other.resolve(case)
        self.assertEqual(case["page_size"], 32)
        with self.assertRaisesRegex(ValueError, "64"):
            glm_dsa.options(case, {"attention_backend": "dsa"})
        case["ops"][2]["input_shapes"][1][-1] = 1024
        self.assertIn("indexer projection", other.resolve(case)["reason"])

    def test_scoped_model_registration_restored_on_load_error(self):
        original, entry = object(), object()
        models = {glm_dsa.ARCH: original}
        registry = NS(models=models, resolve_model_cls=lambda names: (models[names[0]], names[0]))
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with glm_dsa.registration(glm(), registry, entry):
                self.assertIs(models[glm_dsa.ARCH], entry)
                raise RuntimeError("test failure")
        self.assertIs(models[glm_dsa.ARCH], original)

    def test_cache_uses_native_writers_skips_padding_and_snapshots_index_pages(self):
        def buf(shape):
            tensor = Mock(shape=shape, device="gpu", dtype="uint8")
            tensor.stride.return_value = (1,) * len(shape)
            tensor.element_size.return_value = 1
            tensor.view.return_value = tensor
            return tensor

        kv, index = buf((4224, 1, 656)), buf((66, 8448))
        pool = Mock(page_size=64, kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128,
                    kv_buffer=[kv], use_scaled_index_k_cache=True)
        pool.get_index_k_with_scale_buffer.return_value = index
        attn = Mock()
        runner = NS(token_to_kv_pool=pool, model=NS(layer=NS(self_attn=attn)), attn_backend=object())
        torch = Mock()
        torch.arange.side_effect = lambda a, b, **kw: (a, b)
        torch.randn.side_effect = lambda shape, **kw: shape
        context = Mock(return_value=nullcontext())
        with patch.dict(sys.modules, {
            "sglang.srt.utils": NS(is_hcu=lambda: True),
            "sglang.srt.model_executor.forward_context": NS(ForwardContext=NS, forward_context=context),
        }):
            metadata = glm_dsa.init_cache(torch, runner)
        self.assertIs(context.call_args.args[0].attn_backend, runner.attn_backend)
        self.assertEqual([d["shape"] for d in metadata], [[4224, 1, 656], [66, 8448]])
        self.assertEqual(pool.set_mla_kv_buffer.call_args_list[0].args,
                         (attn.attn_mqa, (64, 4160), (4096, 1, 512), (4096, 1, 64)))
        last = attn.indexer._store_index_k_cache.call_args.kwargs
        self.assertEqual((last["out_cache_loc"], last["key"]), ((4160, 4224), (64, 1, 128)))
        locations = MagicMock()
        saved = glm_dsa.snapshot(torch, runner, locations)
        locations.__floordiv__.assert_called_once_with(64)
        self.assertEqual(saved[0][:2], (kv, locations))
        self.assertEqual(saved[1][:2], (index, torch.unique.return_value))
        self.assertGreaterEqual(glm_dsa.cache_bytes(glm(), 4224), 4224 * (656 + 256))

    def test_dispatch_and_raw_extension_abi(self):
        targets = glm_dsa.attention_targets("prefill")
        self.assertTrue(all(t["sampling"] == "all" for t in targets))
        self.assertEqual({t["function"] for t in targets},
                         {"flash_mla_sparse_fwd", "flash_mla_with_kvcache", "sparse_prefill_fwd"})
        for target in glm_dsa.attention_targets("draft_extend"):
            self.assertEqual(target["function"], "flash_mla_with_kvcache")
            self.assertEqual(target["sampling"], "power_of_2")
        original = Mock()
        wrapper = glm_dsa.sparse_prefill_adapter(original)
        self.assertEqual(wrapper.__name__, "sparse_prefill_fwd")
        self.assertIs(wrapper(1, 2, 3, 4, 5, 6, 7), original.return_value)
        original.assert_called_once_with(1, 2, 3, 4, 5, 6, 7)

    def test_native_runtime_checks_sparse_width_and_speculative_width_separately(self):
        case = glm()
        case["native"] = other.resolve(case)
        pool = NS(dsa_kv_cache_store_fp8=True, kv_cache_dim=656, page_size=64,
                  index_head_dim=128, indexer_layer_ids=(0,))
        backend = NS(use_dsa=True, dsa_index_topk=2048, num_q_heads=64, token_to_kv_pool=pool,
                     dsa_prefill_impl="flashmla_auto", dsa_decode_impl="flashmla_kv",
                     topk=1, speculative_num_draft_tokens=4)
        runner = NS(token_to_kv_pool=pool, attn_backend=backend, model=Mock())
        options = dict(speculative_num_draft_tokens=4)
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.memory_pool": NS(DSATokenToKVPool=NS)}):
            glm_dsa.validate(runner, case, options)
            backend.topk = 2048
            with self.assertRaisesRegex(RuntimeError, "speculative"):
                glm_dsa.validate(runner, case, options)
            backend.topk, backend.dsa_index_topk = 1, 1
            with self.assertRaisesRegex(RuntimeError, "indexer"):
                glm_dsa.validate(runner, case, options)
            backend.dsa_index_topk = 2048
            backend.dsa_prefill_impl = backend.dsa_decode_impl = "triton"
            options.update(dsa_prefill_backend="triton", dsa_decode_backend="triton")
            with self.assertRaisesRegex(NotImplementedError, "576"):
                glm_dsa.validate(runner, case, options)
            pool.dsa_kv_cache_store_fp8, pool.kv_cache_dim = False, 576
            glm_dsa.validate(runner, case, options)
            self.assertEqual(glm_dsa.metadata(runner, options)["dsa_kv_cache_dim"], 576)
            self.assertEqual(glm_dsa.cache_bytes(case, 1234)
                             - glm_dsa.cache_bytes(dict(case, **options), 1234), 1234 * 80)
            backend.dsa_decode_impl = "flashmla_kv"
            with self.assertRaisesRegex(NotImplementedError, "requested triton"):
                glm_dsa.validate(runner, case, options)

    def test_hip_triton_takes_actual_branch_and_restores_prior_hooks(self):
        opts = dict(dsa_prefill_backend="triton", dsa_decode_backend="triton")
        for phase, mode, name in (
                ("prefill", "EXTEND", "triton_sparse_mla_fwd"),
                ("target_verify", "TARGET_VERIFY", "triton_sparse_mla_fwd"),
                ("draft_extend", "DRAFT_EXTEND_V2", "triton_sparse_mla_fwd"),
                ("draft_decode", "DECODE", "triton_sparse_mla_decode_splitk")):
            with self.subTest(phase=phase):
                case = dict(glm(phase), **opts)
                target, = glm_dsa.attention_targets(phase, case)
                self.assertEqual(target["function"], name)
                self.assertTrue(target["trace_launches"])
                self.assertEqual(target["sampling"], "all" if phase == "prefill" else "power_of_2")
                calls = []
                def capture_hook(**kwargs):
                    calls.append(kwargs)
                    return 42
                module = NS(**{name: capture_hook})
                batch = NS(forward_mode=NS(name=mode))
                runner = NS(model=NS(observed={}), attn_backend=NS(
                    dsa_prefill_impl="triton", dsa_decode_impl="triton", use_mha=False))
                with patch.dict(sys.modules, {
                    "sglang.srt.utils": NS(is_hcu=lambda: True, is_cuda=lambda: False),
                    "lightop": NS(attention=Mock()),
                    glm_dsa.HCU_FLASH: None, target["module"]: module,
                }):
                    glm_dsa.preflight(case)
                    with glm_dsa.observe(runner, case, opts):
                        with self.assertRaisesRegex(NotImplementedError, "No verified"):
                            glm_dsa.check_dispatch(runner, case, batch)
                        self.assertEqual(getattr(module, name)(indices="input"), 42)
                        glm_dsa.check_dispatch(runner, case, batch)
                        self.assertEqual(runner.model.observed, dict(dsa_entry=name, dsa_calls=1,
                            dsa_stage="prefill" if phase == "prefill" else "decode", dsa_impl="triton"))
                self.assertEqual(calls, [dict(indices="input")])
                self.assertIs(getattr(module, name), capture_hook)

    def test_flashmla_auto_records_actual_sorted_or_paged_entry(self):
        case = glm("prefill")
        resolved = dict(dsa_prefill_backend="flashmla_auto", dsa_decode_backend="flashmla_kv")
        backend = NS(use_mha=False, dsa_prefill_impl="flashmla_sparse")
        runner = NS(model=NS(observed={}), attn_backend=backend)
        batch = NS(forward_mode=NS(name="EXTEND"))
        owner = NS(sparse_prefill_fwd=lambda: 9)
        module = NS(flash_mla_cuda=owner, flash_mla_sparse_fwd=lambda: owner.sparse_prefill_fwd(),
                    flash_mla_with_kvcache=lambda: 7)
        with patch.dict(sys.modules, {"sglang.srt.utils": NS(is_hcu=lambda: True),
                                      glm_dsa.HCU_FLASH: module}):
            with glm_dsa.observe(runner, case, resolved):
                self.assertEqual(module.flash_mla_sparse_fwd(), 9)
                glm_dsa.check_dispatch(runner, case, batch)
                self.assertEqual(runner.model.observed["dsa_entry"], "sparse_prefill_fwd")
                self.assertEqual(runner.model.observed["dsa_calls"], 1)
                backend.dsa_prefill_impl = "flashmla_kv"
                with self.assertRaisesRegex(NotImplementedError, "Unexpected DSA flashmla_kv"):
                    glm_dsa.check_dispatch(runner, case, batch)
                self.assertEqual(module.flash_mla_with_kvcache(), 7)
                glm_dsa.check_dispatch(runner, case, batch)
                self.assertEqual(runner.model.observed["dsa_impl"], "flashmla_kv")
                self.assertEqual(runner.model.observed["dsa_calls"], 2)

    def test_dsa_device_and_layout_restrictions(self):
        case = dict(glm(), dsa_prefill_backend="triton_sparse_mla", dsa_decode_backend="triton")
        with patch.dict(sys.modules, {"sglang.srt.utils": NS(is_hcu=lambda: True, is_cuda=lambda: False)}):
            with self.assertRaisesRegex(NotImplementedError, "SM90"):
                glm_dsa.preflight(case)
        with patch.dict(sys.modules, {"sglang.srt.utils": NS(is_hcu=lambda: False, is_cuda=lambda: True)}):
            with self.assertRaisesRegex(NotImplementedError, "ROCm/HIP"):
                glm_dsa.preflight(dict(case, dsa_prefill_backend="triton"))
        with self.assertRaisesRegex(NotImplementedError, "raw FP8"):
            glm_dsa.check_resolved(NS(dsa_prefill_backend="triton", dsa_decode_backend="flashmla_kv"),
                                   {"dsa_prefill_backend": "triton"})

    def test_absent_hcu_dependencies_fail_before_model_construction(self):
        with patch.dict(sys.modules, {
            "sglang.srt.utils": NS(is_hcu=lambda: True, is_cuda=lambda: False),
            "lightop": NS(attention=Mock(), kvcache=Mock()),
            glm_dsa.HCU_FLASH: NS(),
        }):
            with self.assertRaisesRegex(NotImplementedError, "get_mla_metadata"):
                glm_dsa.preflight()


if __name__ == "__main__":
    unittest.main()
