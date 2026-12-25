"""HCU dsv4 dispatch contracts. These tests need neither SGLang nor a GPU."""

from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    from module_models import deepseek_v4 as v4


class DeepseekV4AttnBackend:
    def _call_flash_mla_with_kvcache(self, **kwargs):
        return "native"

    def forward(self, q, k, v, compress_ratio):
        return self._call_flash_mla_with_kvcache(
            input_dict=self.inputs, compress_ratio=compress_ratio, layer_id=0)


@contextmanager
def runtime(selector="triton", hcu=True, bf16=False):
    envs = NS(SGLANG_HACK_FLASHMLA_BACKEND=NS(get=lambda: selector),
              SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA=NS(get=lambda: bf16))
    kernel = NS(triton_fp8_attention_fwd=Mock(return_value=("output", "lse")))
    modules = {
        "sglang.srt.utils": NS(is_hip=lambda: True, is_cuda=lambda: False, is_hcu=lambda: hcu),
        "sglang.srt.environ": NS(envs=envs),
        "sglang.srt.layers.attention.deepseek_v4_backend": NS(DeepseekV4AttnBackend=DeepseekV4AttnBackend),
        "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix": NS(DeepseekV4HipRadixBackend=object),
        "sglang.srt.mem_cache.deepseek_v4_memory_pool": NS(DeepSeekV4TokenToKVPool=NS),
        "module_models.entry": NS(describe_tensor=lambda x: x),
        "flash_mla": NS(get_mla_metadata=Mock(), flash_mla_with_kvcache=Mock()),
        "sglang.kernels.ops.attention.nsa_triton_decode": kernel,
    }
    with patch.dict(sys.modules, modules):
        yield kernel


def make_case(ratio=0, phase="prefill", dump=True):
    case = dict(phase=phase, native=dict(compress_ratio=ratio), draft_tokens=4,
                targets_to_capture=v4.attention_targets(phase) if dump else [])
    backend = DeepseekV4AttnBackend()
    backend.is_dspark_draft = phase == "dspark"
    pool = NS(sliding_window=128, compression_ratios=[ratio], page_size=256, swa_page_size=256)
    runner = NS(attn_backend=backend, model=NS(observed={}), token_to_kv_pool=pool, page_size=256,
                prefill_attention_backend_str="dsv4", decode_attention_backend_str="dsv4",
                spec_algorithm=NS(is_dspark=lambda: True), server_args=NS(speculative_num_draft_tokens=5))

    def cache(width):
        strides = ((width * 584 + 575) // 576 * 576, 584, 584, 1)
        return NS(ndim=4, shape=(3, width, 1, 584), element_size=lambda: 1, stride=strides.__getitem__)

    indices = NS(ndim=3, shape=(2, 1, 128))
    backend.inputs = dict(q=NS(ndim=4, shape=(2, 1, 64, 512)), k_cache=cache(256), indices=indices,
                          head_dim_v=512, is_fp8_kvcache=True, block_table=None, cache_seqlens=None,
                          softmax_scale=0.1, tile_scheduler_metadata=object(), attn_sink=object(),
                          topk_length=object(), extra_k_cache=cache(256 // ratio) if ratio else None,
                          extra_indices_in_kvcache=indices if ratio else None,
                          extra_topk_length=object() if ratio else None)
    return case, runner


class HcuFlashMLA(unittest.TestCase):
    def test_new_hcu_bf16_gather_default_only_changes_for_triton(self):
        for selector, explicit, initial in (("auto", False, True), ("triton", False, True),
                                            ("triton", True, False), ("triton", True, True)):
            with self.subTest(selector=selector, explicit=explicit, initial=initial), runtime(selector):
                value = [initial]
                setter = Mock(side_effect=lambda x: value.__setitem__(0, x))
                envs = sys.modules["sglang.srt.environ"].envs
                envs.SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA = NS(
                    is_set=lambda: explicit, get=lambda: value[0], set=setter)
                if selector == "triton" and explicit and initial:
                    with self.assertRaisesRegex(NotImplementedError, "BF16_FLASH_MLA=0"):
                        v4.preflight()
                else:
                    v4.preflight()
                if selector == "triton" and not explicit:
                    setter.assert_called_once_with(0)
                else:
                    setter.assert_not_called()

    def test_original_dispatch_on_hcu_default_and_other_hip(self):
        for selector, hcu in (("kernel", True), ("triton", False)):
            with self.subTest(selector=selector), runtime(selector, hcu) as kernel:
                case, runner = make_case()
                v4.preflight()
                v4.configure_worker([case])
                v4.validate(runner, case, {})
                self.assertEqual(case["targets_to_capture"], v4.attention_targets("prefill"))
                self.assertEqual(runner.attn_backend.forward(None, None, None, 0), "native")
                kernel.triton_fp8_attention_fwd.assert_not_called()

    def test_triton_preserves_kwargs_and_uses_live_symbol_only_on_this_instance(self):
        for phase, ratio in (("dspark", 0), ("target_verify", 4), ("prefill", 128)):
            with self.subTest(phase=phase), runtime() as kernel:
                case, runner = make_case(ratio, phase)
                del sys.modules["flash_mla"].flash_mla_with_kvcache
                v4.preflight()
                v4.configure_worker([case])
                target, = case["targets_to_capture"]
                self.assertFalse(target["optional"])
                self.assertEqual(target["function"], "triton_fp8_attention_fwd")
                self.assertEqual(target["sampling"], "all" if phase == "prefill" else "power_of_2")
                v4.validate(runner, case, {})
                backend = runner.attn_backend
                wrapped = Mock(wraps=kernel.triton_fp8_attention_fwd)
                kernel.triton_fp8_attention_fwd = wrapped
                self.assertEqual(backend.forward(None, None, None, ratio), "output")
                self.assertEqual(set(wrapped.call_args.kwargs), set(backend.inputs))
                for key, value in backend.inputs.items():
                    self.assertIs(wrapped.call_args.kwargs[key], value)
                self.assertEqual(runner.model.observed["flashmla_target"], v4.TRITON_TARGET)
                self.assertEqual(runner.model.observed["flashmla_calls"], 1)
                self.assertEqual(DeepseekV4AttnBackend()._call_flash_mla_with_kvcache(), "native")

    def test_no_dump_still_uses_triton_and_detects_bypass_on_later_call(self):
        with runtime():
            case, runner = make_case(dump=False)
            v4.configure_worker([case])
            self.assertEqual(case["targets_to_capture"], [])
            v4.validate(runner, case, {})
            backend = runner.attn_backend
            self.assertEqual(backend.forward(None, None, None, 0), "output")
            backend._call_flash_mla_with_kvcache = Mock(return_value="other")
            with self.assertRaisesRegex(NotImplementedError, "SPLIT_PREFILL"):
                backend.forward(None, None, None, 0)

    def test_explicit_targets_keep_their_policy(self):
        with runtime():
            case, _ = make_case(phase="target_verify")
            custom = [dict(module="other", function="other_op", sampling="all"),
                      dict(module="sglang.kernels.ops.attention.nsa_triton_decode",
                           function="triton_fp8_attention_fwd", sampling="all")]
            case["targets_to_capture"].extend(custom)
            v4.configure_worker([case])
            self.assertEqual(case["targets_to_capture"], custom)

    def test_incompatible_inputs_and_dependencies_never_fall_back(self):
        with runtime(bf16=True), self.assertRaisesRegex(NotImplementedError, "BF16"):
            v4.preflight()
        with runtime() as kernel:
            case, runner = make_case(4)
            v4.configure_worker([case])
            v4.validate(runner, case, {})
            backend = runner.attn_backend
            bad = [dict(is_fp8_kvcache=False), dict(extra_k_cache=None), dict(head_dim_v=256),
                   dict(indices=None), dict(k_cache=backend.inputs["extra_k_cache"])]
            for overrides in bad:
                with patch.dict(backend.inputs, overrides), self.assertRaises(NotImplementedError):
                    backend.forward(None, None, None, 4)
            kernel.triton_fp8_attention_fwd.assert_not_called()
            del kernel.triton_fp8_attention_fwd
            with self.assertRaisesRegex(NotImplementedError, "triton_fp8_attention_fwd"):
                v4.preflight()


if __name__ == "__main__":
    unittest.main()
