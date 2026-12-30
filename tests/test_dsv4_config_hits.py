"""Check DSV4 replay and native dispatch contracts without importing GPU code."""

import json
from pathlib import Path
import pickle
import sys
import tempfile
from textwrap import indent
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import check_config_hits as check


ENTRY = "fused_gather_attn_decode_dsv4"
KERNEL = "_fused_gather_attn_dsv4_kernel"
DEVICE = {"arch": "gfx938", "compute_units": 72}
LABEL = "gfx938_cu72"
OPTIONS = dict(BLOCK_H=64, BLOCK_N=32, num_warps=4, num_ctas=1, num_stages=1)
ARGS = dict(q="240x64x512xbf16=0", kv_cache="1244x256x1x584xf8_e4m3fn=0", indices="240x192xi32=0",
            block_size=256, sm_scale=0.04419417382415922, topk_length="240xi32=133", attn_sink="64xf32=0")
KEY = str((256, 64, 192, "torch.bfloat16", "torch.uint8", "torch.int32", "torch.int32",
           "torch.float32", "torch.bfloat16", "torch.float32"))
SOURCE = check.DSV4_GLOBALS + "\n".join(
    f"def {name}({args}):\n{indent(check.DSV4_FUNCTIONS[name], '    ')}"
    for name, args in (("get_gpu_label", ""), ("_bucket_total_tokens", "total_tokens"),
                       ("_load_configs", ""), ("_get_key", "args"), ("_get_config", "kernel_name, key"))
) + f'''
@triton.jit
def {KERNEL}(Q, KV_Cache, **kwargs):
    raise RuntimeError("the build host must not import the kernel")

def {ENTRY}(q, kv_cache, indices, block_size, sm_scale, topk_length=None, attn_sink=None, s_q=1):
{indent(check.DSV4_HOST.replace("    pass", "    return split_kernel()"), "    ")}
'''


class DSV4ConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, *, args=ARGS, key=KEY, options=OPTIONS, source=SOURCE, nested="", entry=ENTRY, folder="configs"):
        root = Path(tempfile.mkdtemp(dir=self.root))
        (root / "inputs").mkdir()
        pt = f"inputs/{ENTRY}-1815e475dcd4.pt"
        with ZipFile(root / pt, "w") as archive:
            archive.writestr("test/data.pkl", pickle.dumps({"func_name": entry, "inputs": args}))
        (root / "fixed.py").write_text(source, encoding="utf-8")
        config = root / folder / nested / f"{KERNEL}-device={LABEL}.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({"config": {key: options}}), encoding="utf-8")
        # Build a real sealed inventory without a new Git repository per negative case.
        with patch.object(check.workspace, "_git_baseline"):
            check.workspace.seal(root, operator="test." + ENTRY, entry=ENTRY, code=["fixed.py"], pt=pt,
                                 runtime=[config.relative_to(root).as_posix()])
        return root

    def hits(self, root, device=DEVICE):
        return check.check_config_hits(root, module="fixed", device=device, environment=[])

    def test_matches_recorded_non_split_key_and_sealed_options(self):
        for nested in ("", KERNEL):
            root = self.fixture(nested=nested)
            hit, = self.hits(root, {**DEVICE, "name": "different display name"})
            path = Path("configs") / nested / f"{KERNEL}-device={LABEL}.json"
            self.assertEqual(hit, dict(kernel=KERNEL, key=KEY, path=path.as_posix(), device=LABEL,
                                       options=OPTIONS, sha256=check.workspace._file_sha256(root / path)))
            self.assertFalse((root / "output").exists())
        options = {**OPTIONS, "num_warps": 8, "waves_per_eu": 2}
        changed = SOURCE.replace('raise RuntimeError("the build host must not import the kernel")', 'return 1')
        self.assertEqual(self.hits(self.fixture(options=options, source=changed))[0]["options"], options)

    def test_legacy_inventory_requires_its_matching_loader(self):
        legacy = SOURCE.replace('/ "configs"', '/ "config"')
        old = self.fixture(source=legacy, folder="config", nested=KERNEL)
        self.assertEqual(self.hits(old)[0]["path"], f"config/{KERNEL}/{KERNEL}-device={LABEL}.json")
        for source, folder in ((legacy, "configs"), (SOURCE, "config")):
            with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "native configuration contract"):
                self.hits(self.fixture(source=source, folder=folder))

    def test_casts_q_views_cache_and_keeps_both_placeholder_dtypes(self):
        args = dict(ARGS, q="288x64x512xf16=0", indices="288x128xi64=0")
        del args["topk_length"], args["attn_sink"]
        key = str((512, 64, 128, "torch.bfloat16", "torch.uint8", "torch.int64", "torch.float32",
                   "torch.float32", "torch.bfloat16", "torch.float32"))
        self.assertEqual(self.hits(self.fixture(args=args, key=key))[0]["key"], key)

    def test_rejects_mismatched_pt_route_or_device(self):
        root = self.fixture()
        with self.assertRaisesRegex(ValueError, "gfx938_cu80"):
            self.hits(root, {**DEVICE, "compute_units": 80})
        with self.assertRaisesRegex(ValueError, "PT entry"):
            self.hits(self.fixture(entry="unrelated"))
        with self.assertRaisesRegex(ValueError, "Split-K"):
            self.hits(self.fixture(args=dict(ARGS, indices="240x8192xi32=0")))
        with self.assertRaisesRegex(ValueError, "key miss"):
            self.hits(self.fixture(key=KEY.replace("256, 64", "240, 64")))
        with self.assertRaisesRegex(ValueError, "would ignore"):
            self.hits(self.fixture(nested="wrong_kernel"))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            next((root / "configs").glob("*.json")).write_text("{}")
            self.hits(root)

    def test_checks_replay_strides_and_dimensions(self):
        root = self.fixture()
        entry, values, raw = check.read_pt(next((root / "inputs").glob("*.pt")), metadata_only=True)
        for name in ("kv_cache", "attn_sink", "topk_length"):
            invalid = {**values, name: dict(values[name], stride=[2] * len(values[name]["shape"]))}
            with self.subTest(name=name), patch.object(check, "read_pt", return_value=(entry, invalid, raw)), \
                    self.assertRaisesRegex(ValueError, "contiguous packed layout"):
                self.hits(root)
        for changed in (dict(s_q=3), dict(block_size=128), dict(indices="240x192xf32=0"),
                        dict(q="240x64x128xbf16=0"), dict(kv_cache="1244x256x1x584xf16=0")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "DSV4"):
                self.hits(self.fixture(args={**ARGS, **changed}))

    def test_rejects_options_that_trigger_native_fallback(self):
        for changed in (dict(BLOCK_N=8), dict(BLOCK_H=48), dict(num_warps=0), dict(num_stages=0),
                        dict(num_ctas=0), dict(kpack=-1), dict(kpack=True), dict(unknown=0)):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "would reject options"):
                self.hits(self.fixture(options={**OPTIONS, **changed}))

    def test_rejects_changed_dispatch_or_loader(self):
        for before, after in (
            ("topk >= SPLITK_TOPK_THRESHOLD", "topk > SPLITK_TOPK_THRESHOLD"),
            ("h_q, topk,\n", "topk, h_q,\n"),
            ("kv_cache.view(torch.uint8)", "kv_cache"),
            ("stride_kv_block = kv_uint8.stride(0)", "stride_kv_block = 0"),
            ("n <<= 1", "n += 1"),
            ("return config\n", "return default\n"),
            ("get_gpu_label()),", "'gfx938_cu72'),"),
        ):
            changed = SOURCE.replace(before, after, 1)
            self.assertNotEqual(changed, SOURCE)
            with self.subTest(before=before), self.assertRaisesRegex(ValueError, "native configuration contract"):
                self.hits(self.fixture(source=changed))
