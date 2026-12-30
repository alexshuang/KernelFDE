import json
from pathlib import Path
import pickle
import sys
import tempfile
from textwrap import indent
import unittest
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
sys.path.insert(0, str(SCRIPTS))
from check_config_hits import check_config_hits, FUSION_GUARD_BODY, GROUPED_KERNEL, NATIVE_FUNCTIONS, NATIVE_GLOBALS, REDUCE_KERNEL, V_SPECIALIZATION_SETUP, workspace
import render_profiling as profiling


DEVICE = {"arch": "gfx938", "compute_units": 72}
LABEL = "gfx938_cu72"
ENTRY = "decode_attention_fwd"
PT = "inputs/decode_attention_fwd-01234567abcd.pt"
GROUPED_KEY_ARGS = "Lk, Lv, kv_group_num, page_size, has_mla, forced_kv_splits > 0, q, k_buffer, v_buffer, kv_indptr, kv_indices, att_out, att_lse, num_kv_splits, aux0"
GROUPED_KEY = str((128, 128, 4, 64, False, False, "torch.bfloat16", "torch.float8_e4m3fn",
                   "torch.float8_e4m3fn", "torch.int32", "torch.int64", "torch.float32", "torch.float32", "torch.int32"))
REDUCE_KEY = str((128, 1, False, "torch.float32", "torch.float32", "torch.bfloat16", "torch.int32", "torch.int32"))
GROUPED_OPTIONS = {"BLOCK_N": 64, "num_warps": 1, "num_stages": 1, "waves_per_eu": 2}
REDUCE_OPTIONS = {"num_warps": 1, "num_stages": 3}

NATIVE_SOURCE = NATIVE_GLOBALS + "\n" + "\n\n".join(
    f"def {name}({arguments}):\n{indent(NATIVE_FUNCTIONS[name].strip(), '    ')}"
    for name, arguments in (("get_gpu_label", ""), ("_load_configs", ""), ("_get_key", "args"),
                            ("_get_config", "kernel_name, key"))
) + f'''

def _mla_tuning_applies(has_mla, head_dim):
    return (_is_hip and has_mla and head_dim == 576 and is_gfx95_supported()
            and envs.SGLANG_MLA_DECODE_TUNE.get())

def _mla_launch_plan(q, k_buffer, max_kv_splits, has_mla):
    if not _mla_tuning_applies(has_mla, k_buffer.shape[-1]):
        return False, 0

def decode_attention_fwd(q, k_buffer, v_buffer, o, kv_indptr, kv_indices, attn_logits, attn_lse,
                         num_kv_splits, max_kv_splits, sm_scale, k_scale, v_scale, logit_cap=0.0,
                         sinks=None, xai_temperature_len=-1, has_mla=False, use_pdl=False, page_size=1,
                         score_mod=None, aux_tensors=None, enable_lean=None, lean_locks=None):
    assert max_kv_splits == attn_logits.shape[2]
    assert q.shape[0] <= kv_indptr.shape[0] - 1
    assert q.shape[0] <= attn_logits.shape[0]
    if _kv_layout_hcu_fa and v_buffer.ndim == 4:
        kv_head_num = v_buffer.shape[-3]
    else:
        kv_head_num = v_buffer.shape[-2]
    kv_group_num = q.shape[1] // kv_head_num
    if _is_hip and lean_locks is not None:
        return _decode_lean_attention_fwd()
    if kv_group_num == 1:
        decode_attention_fwd_normal()
    else:
        decode_attention_fwd_grouped(
            q, k_buffer, v_buffer, o, kv_indptr, kv_indices, attn_logits, attn_lse,
            num_kv_splits, max_kv_splits, sm_scale * k_scale, v_scale,
            logit_cap=logit_cap, sinks=sinks, xai_temperature_len=xai_temperature_len, has_mla=has_mla,
            use_pdl=use_pdl, page_size=page_size, score_mod=score_mod, aux_tensors=aux_tensors,
        )

def decode_attention_fwd_grouped(q, k_buffer, v_buffer, o, kv_indptr, kv_indices, attn_logits, attn_lse,
                                 num_kv_splits, max_kv_splits, sm_scale_withk, v_scale, logit_cap, sinks,
                                 xai_temperature_len, has_mla, use_pdl, page_size, score_mod, aux_tensors):
    tune_mla, forced_kv_splits = _mla_launch_plan(q, k_buffer, max_kv_splits, has_mla)
    _decode_grouped_att_m_fwd(
        q, k_buffer, v_buffer, attn_logits, attn_lse, kv_indptr, kv_indices, num_kv_splits,
        max_kv_splits, sm_scale_withk, logit_cap, xai_temperature_len, has_mla=has_mla,
        use_pdl=use_pdl, page_size=page_size, score_mod=score_mod, aux_tensors=aux_tensors,
        tune_mla=tune_mla, forced_kv_splits=forced_kv_splits,
    )
    _decode_softmax_reducev_fwd(
        attn_logits, attn_lse, q, o, v_scale, v_buffer, kv_indptr, num_kv_splits,
        max_kv_splits, sinks, use_pdl=use_pdl, forced_kv_splits=forced_kv_splits,
    )

def _decode_grouped_att_m_fwd(q, k_buffer, v_buffer, att_out, att_lse, kv_indptr, kv_indices,
                            num_kv_splits, max_kv_splits, sm_scale_withk, logit_cap, xai_temperature_len,
                            has_mla, use_pdl, page_size, score_mod, aux_tensors, tune_mla, forced_kv_splits):
    Lk = k_buffer.shape[-1]
    if _kv_layout_hcu_fa and v_buffer.ndim == 4:
        Lv = v_buffer.shape[-2]
    else:
        Lv = v_buffer.shape[-1]
    if _kv_layout_hcu_fa and k_buffer.ndim == 4:
        kv_head_num = k_buffer.shape[-3]
    else:
        kv_head_num = k_buffer.shape[-2]
    kv_group_num = q.shape[1] // kv_head_num
    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(score_mod, aux_tensors)
    kernel_name = {GROUPED_KERNEL!r}
    key = _get_key([{GROUPED_KEY_ARGS}])
    config = _get_config(kernel_name, key)
    if config is None:
        config = dict(BLOCK_N=32, num_warps=4, num_stages=2)
    {GROUPED_KERNEL}[grid](**config)

def _decode_softmax_reducev_fwd(logits, lse, q, o, v_scale, v_buffer, kv_indptr, num_kv_splits,
                               max_kv_splits, sinks, use_pdl, forced_kv_splits):
    if _kv_layout_hcu_fa and v_buffer.ndim == 4:
        Lv = v_buffer.shape[-2]
    else:
        Lv = v_buffer.shape[-1]
    MAX_KV_SPLITS = max_kv_splits
    HAS_SINK = sinks is not None
    kernel_name = {REDUCE_KERNEL!r}
    key = _get_key([Lv, MAX_KV_SPLITS, HAS_SINK, logits, lse, o, kv_indptr, num_kv_splits, sinks])
    config = _get_config(kernel_name, key)
    if config is None:
        config = dict(num_warps=4, num_stages=2)
    {REDUCE_KERNEL}[grid](**config)
'''

FUSED_SOURCE = NATIVE_SOURCE.replace(
    "    _decode_grouped_att_m_fwd(\n",
    '''    fuse = _can_fuse_grouped_single_split(
        q, k_buffer, v_buffer, o, attn_logits, attn_lse, kv_indptr, kv_indices,
        num_kv_splits, max_kv_splits, forced_kv_splits, page_size, has_mla, use_pdl, sinks, score_mod, aux_tensors,
    )
    _decode_grouped_att_m_fwd(
''',
    1,
).replace(
    "        tune_mla=tune_mla, forced_kv_splits=forced_kv_splits,\n    )\n    _decode_softmax_reducev_fwd(",
    '''        tune_mla=tune_mla, forced_kv_splits=forced_kv_splits,
        fused_output=o if fuse else None, fused_v_scale=v_scale if fuse else 1.0,
    )
    if fuse:
        return
    _decode_softmax_reducev_fwd(''',
    1,
).replace(
    "has_mla, use_pdl, page_size, score_mod, aux_tensors, tune_mla, forced_kv_splits):",
    "has_mla, use_pdl, page_size, score_mod, aux_tensors, tune_mla, forced_kv_splits,\n"
    "                            fused_output=None, fused_v_scale=1.0):",
    1,
).replace(
    f"    {GROUPED_KERNEL}[grid](**config)",
    f'''    {GROUPED_KERNEL}[grid](
        FUSE_SINGLE_SPLIT=fused_output is not None, Fused_O=fused_output,
        stride_fused_ob=fused_output.stride(0) if fused_output is not None else 0,
        stride_fused_oh=fused_output.stride(1) if fused_output is not None else 0,
        fused_v_scale=fused_v_scale, **config,
    )''',
    1,
) + '''

def _can_fuse_grouped_single_split(
    q, k_buffer, v_buffer, o, attn_logits, attn_lse, kv_indptr, kv_indices,
    num_kv_splits, max_kv_splits, forced_kv_splits, page_size, has_mla, use_pdl, sinks, score_mod, aux_tensors,
):
''' + indent(FUSION_GUARD_BODY, "    ")


def specialized_source():
    start = FUSED_SOURCE.index(f"    {GROUPED_KERNEL}[grid](\n")
    stop = FUSED_SOURCE.index("\n    )", start) + len("\n    )")
    launch = FUSED_SOURCE[start:stop].replace(
        "fused_v_scale=fused_v_scale, **config,",
        "fused_v_scale=fused_v_scale, PAGE_SIZE=page_size, BLOCK_DV=BLOCK_DV, Lv=Lv,\n"
        "        V_FULL_PAGES=v_full_pages, V_SPECIALIZATION=v_specialization,\n"
        "        V_Scatter_Flags=v_scatter_flags, **config,",
    )
    return (
        FUSED_SOURCE[:start]
        + "    grid = (head_tiles, batch, forced_kv_splits or MAX_KV_SPLITS)\n"
        + indent(V_SPECIALIZATION_SETUP.strip() + "\n", "    ")
        + "    for v_specialization in ((1, 2) if specialize_v else (0,)):\n"
        + indent(launch, "    ")
        + FUSED_SOURCE[stop:]
    )


class FixedProfilingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, *, code=NATIVE_SOURCE, options=None, reduce_options=REDUCE_OPTIONS,
                entry=ENTRY, arguments=None, nested=False):
        root = Path(tempfile.mkdtemp(dir=self.root))
        (root / "inputs").mkdir()
        specs = {"q": "2x32x128xbf16=0", "k_buffer": "16x8x64x128xf8_e4m3fn=0",
                 "v_buffer": "16x8x128x64xf8_e4m3fn=0", "o": "2x32x128xbf16=0", "kv_indptr": "3xi32=0",
                 "kv_indices": "64xi64=0", "attn_logits": "2x32x1x129xf32=0", "attn_lse": "2x32x1xf32=0",
                 "num_kv_splits": "2xi32=1", "max_kv_splits": 1, "sm_scale": 0.125,
                 "k_scale": 1.0, "v_scale": 1.0, "page_size": 64}
        if arguments:
            specs.update(arguments)
        with ZipFile(root / PT, "w") as archive:
            archive.writestr("test/data.pkl", pickle.dumps({"func_name": entry, "inputs": specs}))
        (root / "decode_attention.py").write_text(code, encoding="utf-8")
        paths = []
        for kernel, key, values in ((GROUPED_KERNEL, GROUPED_KEY, GROUPED_OPTIONS if options is None else options),
                                     (REDUCE_KERNEL, REDUCE_KEY, reduce_options)):
            relative = Path("configs") / (kernel if nested else "") / f"{kernel}-device={LABEL}.json"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"config": {key: values}, "path": {key: "/old/cache"}}), encoding="utf-8")
            paths.append(relative.as_posix())
        workspace.seal(root, operator=entry, entry=entry, pt=PT, code=["decode_attention.py"], runtime=paths)
        return root

    def check(self, case, *, device=DEVICE, environment=()):
        return check_config_hits(case, module="decode_attention", device=device, environment=list(environment))

    def test_actual_pt_metadata_and_native_key_order(self):
        case = self.fixture(nested=True)
        hits = self.check(case)
        self.assertEqual([(hit["kernel"], hit["key"], hit["device"]) for hit in hits],
                         [(GROUPED_KERNEL, GROUPED_KEY, LABEL), (REDUCE_KERNEL, REDUCE_KEY, LABEL)])
        for hit in hits:
            self.assertEqual(hit["sha256"], workspace._file_sha256(case / hit["path"]))
        self.assertFalse((case / "output").exists())

    def test_fused_key_receipt_retains_validated_reduction_fallback(self):
        arguments = {"attn_logits": "2x32x1x128xf32=0"}
        case = self.fixture(code=FUSED_SOURCE, arguments=arguments)
        hits = self.check(case)
        self.assertEqual([(hit["kernel"], hit["key"], hit["device"]) for hit in hits],
                         [(GROUPED_KERNEL, GROUPED_KEY, LABEL)])
        self.assertFalse((case / "output").exists())
        with self.assertRaisesRegex(ValueError, f"would reject options in .*{REDUCE_KERNEL}"):
            self.check(self.fixture(code=FUSED_SOURCE, arguments=arguments, reduce_options={"num_warps": 1}))
        fallback = self.fixture(code=FUSED_SOURCE, arguments={**arguments, "use_pdl": True})
        self.assertEqual([hit["kernel"] for hit in self.check(fallback)], [GROUPED_KERNEL, REDUCE_KERNEL])

    def test_rejects_changes_to_guarded_fused_route(self):
        for before, after, message in (
            ("    if fuse:\n        return", "    if not fuse:\n        return", "Unsupported guarded single-split route"),
            ('get_gpu_label() == "gfx938_cu72"', 'get_gpu_label() != "gfx938_cu72"', "native configuration contract"),
            ("Fused_O=fused_output", "Fused_O=None", "Unsupported guarded single-split kernel arguments"),
        ):
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, message):
                self.check(self.fixture(code=FUSED_SOURCE.replace(before, after, 1)))

    def test_v_specialization_uses_same_grouped_winner_and_keeps_reduction_fallback(self):
        code = specialized_source()
        arguments = {"attn_logits": "2x32x1x128xf32=0"}
        hits = self.check(self.fixture(code=code, arguments=arguments))
        self.assertEqual([(hit["kernel"], hit["key"]) for hit in hits], [(GROUPED_KERNEL, GROUPED_KEY)])
        fallback = self.fixture(code=code, arguments={**arguments, "use_pdl": True})
        self.assertEqual([hit["kernel"] for hit in self.check(fallback)], [GROUPED_KERNEL, REDUCE_KERNEL])

    def test_rejects_changes_to_v_specialization_launch_order_and_guards(self):
        code = specialized_source()
        for before, after in (
            ("(1, 2) if specialize_v", "(2, 1) if specialize_v"),
            ("and max_kv_splits == 1", "and max_kv_splits >= 1"),
            ("V_Scatter_Flags=v_scatter_flags", "V_Scatter_Flags=None"),
            ("forced_kv_splits or MAX_KV_SPLITS)", "MAX_KV_SPLITS)"),
        ):
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, "V specialization|native configuration contract"):
                self.check(self.fixture(code=code.replace(before, after, 1)))

    def test_rejects_mismatched_gpu_and_key(self):
        case = self.fixture()
        with self.assertRaisesRegex(ValueError, "Missing native configuration.*gfx938_cu80"):
            self.check(case, device={**DEVICE, "compute_units": 80})
        changed = NATIVE_SOURCE.replace("kv_group_num, page_size, has_mla", "page_size, kv_group_num, has_mla", 1)
        with self.assertRaisesRegex(ValueError, "key miss.*128, 128, 64, 4"):
            self.check(self.fixture(code=changed))

    def test_rejects_unsupported_input_and_reassigned_options(self):
        case = self.fixture(arguments={"has_mla": True})
        with self.assertRaisesRegex(ValueError, "Unsupported replay route"):
            self.check(case)
        with self.assertRaisesRegex(ValueError, "Unsupported replay route"):
            self.check(self.fixture(), environment=["SGLANG_KV_LAYOUT_HCU_FA=0"])
        changed = NATIVE_SOURCE.replace(f"    {GROUPED_KERNEL}[grid]", f"    config = {{}}\n    {GROUPED_KERNEL}[grid]")
        with self.assertRaisesRegex(ValueError, "accepted native configuration reaches"):
            self.check(self.fixture(code=changed))
        with self.assertRaisesRegex(ValueError, "No build-time native configuration recipe"):
            self.check(self.fixture(entry="stream_copy"))

    def test_rejects_native_options_with_invalid_keys_or_types(self):
        for options in ({"num_warps": 1, "num_stages": 2}, {**GROUPED_OPTIONS, "num_warps": True},
                        {**GROUPED_OPTIONS, "unexpected_flag": 0}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "would reject options"):
                self.check(self.fixture(options=options))

    def test_rejects_duplicate_nested_and_flat_config_exports(self):
        nested = self.root / GROUPED_KERNEL
        nested.mkdir()
        for parent in (self.root, nested):
            (parent / f"{GROUPED_KERNEL}-device={LABEL}.json").write_text(
                json.dumps({"config": {GROUPED_KEY: GROUPED_OPTIONS}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate kernel-device configuration export"):
            workspace.read_frozen_configs(self.root)

    def test_prepare_uses_plain_replay_and_final_returns_to_autotuning(self):
        source = self.root / "raw"
        (source / "inputs").mkdir(parents=True)
        (source / "inputs/op-a1.pt").write_bytes(b"recorded PT")
        (source / profiling.COLLECTOR).write_bytes(b"# tuned collector\n")
        (source / "direct_case.py").write_bytes(b"def op(): pass\n")
        (source / "tune_case.py").write_bytes(b"def op(): pass\n")
        configs = self.root / "captured"
        configs.mkdir()
        config = configs / f"{GROUPED_KERNEL}-device={LABEL}.json"
        config.write_bytes(json.dumps({"config": {GROUPED_KEY: GROUPED_OPTIONS},
                                       "path": {GROUPED_KEY: "/old/cache"}}).encode())

        fixed = self.root / "fixed"
        profiling.prepare(source, fixed, fixed_module="direct_case", tune_module="tune_case",
                          frozen_configs=configs, full_capture=True, operator="op", entry="op",
                          pt="inputs/op-a1.pt", code=["direct_case.py", "tune_case.py"])
        fixed_replay = (fixed / "prof.py").read_text(encoding="utf-8")
        self.assertIn("from direct_case import op", fixed_replay)
        self.assertNotIn("record_configured_replay", fixed_replay)
        self.assertNotIn("fixed_profile", fixed_replay)
        self.assertEqual((fixed / "configs" / config.name).read_bytes(), config.read_bytes())
        self.assertFalse((fixed / "fixed_profile.py").exists())

        tuned = self.root / "tuned"
        profiling.prepare(fixed, tuned, tune_module="tune_case", full_capture=True)
        self.assertIn("from tune_case import op", (tuned / "prof.py").read_text(encoding="utf-8"))
        self.assertFalse((tuned / "configs").exists())
        self.assertEqual((fixed / "configs" / config.name).read_bytes(), config.read_bytes())


if __name__ == "__main__":
    unittest.main()
