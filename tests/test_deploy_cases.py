"""CPU-only tests of the PT-to-benchmark deployment adapter."""

import hashlib
import io
import json
import pickle
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
from zipfile import ZipFile


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/kernel-deploy/scripts"))
try:
    from decode_cases import prepare_cases
finally:
    sys.path.pop(0)


BENCH = '''from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class DecodeCase:
    batch: int
    context: int | tuple[int, ...]
    q_heads: int
    kv_heads: int
    Lk: int
    Lv: int
    cache_pages: int
    page_size: int = 1
    layout: str = "token"
    q_dtype: str = "bfloat16"
    kv_dtype: str = "bfloat16"
    max_kv_splits: int = 1
    kv_splits: int = 1
    prefill_context: int | None = None
    sm_scale: float | None = None
    k_scale: float = 1.0
    v_scale: float = 1.0
    logit_cap: float = 0.0
    xai_temperature_len: int = -1
    has_mla: bool = False
    use_pdl: bool = False
    enable_lean: bool | None = None


# The old Excel recordings contained many steps.
RECORDED_CASES = {
    f"step_{step}": DecodeCase(2, 2 + step, 4, 1, 8, 8, 9, page_size=4, layout="hnd",
                               kv_dtype="float8_e4m3fn", prefill_context=2)
    for step in (1, 2, 4)
}

PRESERVE = "local customization"
CUSTOM_CASES: dict[str, DecodeCase] = {}
if RECORDED_CASES.keys() & CUSTOM_CASES.keys():
    raise ValueError("duplicate recorded cases")
CASES = {**RECORDED_CASES, **CUSTOM_CASES}


def list_cases():
    print(tuple(CASES))


if __name__ == "__main__" and "--list-cases" in sys.argv:
    list_cases()
    raise SystemExit(0)

import torch
import triton


def make_inputs(spec, batch, device):
    if not 1 <= spec.kv_splits <= spec.max_kv_splits:
        raise ValueError("bad splits")
    return dict(num_kv_splits=torch.full((batch,), spec.kv_splits, dtype=torch.int32, device=device))
'''

TUNE = '''"""Tune offline.
The recorded steps share one key: sequence lengths live in the CSR tensors.
"""
import torch
import triton
from bench_decode_attention import CASES, CUSTOM_CASES, make_inputs
'''


class Tensor:
    def __init__(self, key, values, dtype):
        self.key, self.values, self.dtype = key, values, dtype

    def __reduce__(self):
        storage = getattr(sys.modules["torch"], self.dtype)()
        storage.key, storage.count = self.key, len(self.values)
        return sys.modules["torch._utils"]._rebuild_tensor, (storage, 0, (storage.count,), (1,))


class TensorPickler(pickle.Pickler):
    def persistent_id(self, obj):
        if type(obj).__name__ in ("IntStorage", "LongStorage"):
            return "storage", type(obj), obj.key, "cpu", obj.count
        return None


def dump(path, lengths=(3, 3), splits=None, entry="decode_attention_fwd",
         heads=4, kv_heads=1, dim=8, pages=9, page=4, **options):
    """Small torch.save ZIP. Only CSR and non-constant splits need real storage."""
    batch = len(lengths)
    ptr, slots = [0], []
    for length in lengths:
        start = (max(slots, default=-1) // page + 1) * page
        slots.extend(range(start, start + length))
        ptr.append(len(slots))
    maximum = max(splits) if splits else 1
    inputs = dict(
        q=f"{batch}x{heads}x{dim}xbf16=0", o=f"{batch}x{heads}x{dim}xbf16=0",
        k_buffer=f"{pages}x{kv_heads}x{page}x{dim}xf8_e4m3fn=0",
        v_buffer=f"{pages}x{kv_heads}x{dim}x{page}xf8_e4m3fn=0",
        kv_indptr=Tensor("ptr", ptr, "IntStorage"), kv_indices=Tensor("slots", slots, "LongStorage"),
        attn_logits=f"{batch}x{heads}x{maximum}x{dim}xf32=0",
        attn_lse=f"{batch}x{heads}x{maximum}xf32=0",
        num_kv_splits=Tensor("splits", splits, "IntStorage") if splits else f"{batch}xi32=1",
        max_kv_splits=maximum, sm_scale=dim ** -0.5, k_scale=1.0, v_scale=1.0, page_size=page,
    )
    inputs.update(options)
    torch, utils = ModuleType("torch"), ModuleType("torch._utils")
    torch._utils = utils
    for name in ("IntStorage", "LongStorage"):
        setattr(torch, name, type(name, (), {"__module__": "torch"}))
    utils._rebuild_tensor = type("_rebuild_tensor", (), {"__module__": "torch._utils"})
    buf = io.BytesIO()
    with patch.dict(sys.modules, {"torch": torch, "torch._utils": utils}):
        TensorPickler(buf, protocol=2).dump(dict(func_name=entry, inputs=inputs))
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("t/data.pkl", buf.getvalue())
        for obj in inputs.values():
            if isinstance(obj, Tensor):
                fmt = "i" if obj.dtype == "IntStorage" else "q"
                archive.writestr("t/data/" + obj.key, struct.pack("<" + fmt * len(obj.values), *obj.values))


class DeployCasesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "src"
        self.dest = Path(temp.name) / "dest"
        self.src.mkdir()
        self.dest.mkdir()
        self.pt = self.src / "inputs" / "first.pt"
        self.bench = "bench_decode_attention.py"
        self.tune = "tune_decode_attention.py"
        (self.src / self.bench).write_text(BENCH, encoding="utf-8")
        (self.src / self.tune).write_text(TUNE, encoding="utf-8")

    def build(self, dest=None):
        return prepare_cases(self.src, dest, "decode_attention", "decode_attention_fwd")

    def stage(self, bench, tune):
        for name, data in [(self.bench, bench), (self.tune, tune)]:
            (self.dest / name).write_bytes(data)

    def listing(self, name):
        return subprocess.check_output([sys.executable, "-B", "-S", str(self.dest / name), "--list-cases"],
                                       text=True)

    def test_fresh_all_pt_sources_and_offline_listing(self):
        dump(self.pt, lengths=(227,) * 512, heads=32, kv_heads=8, dim=128, pages=18334, page=64)
        dump(self.pt.parent / "ignored.pt", entry="another_op")
        bench, tune, report = self.build()
        name = "b_512-ctx_227-qh_32-kvh_8-lk_128-lv_128-cp_18334-ps_64-hnd-kv_f8e4m3fn"
        self.assertEqual(list(report["new"]), [name])
        self.assertEqual(report["old"], {})
        self.assertEqual(report["sources"], [
            dict(path="inputs/first.pt", sha256=hashlib.sha256(self.pt.read_bytes()).hexdigest(), case=name)
        ])
        self.assertNotRegex((bench + tune).decode(), r"RECORDED_CASES|recorded steps|step_|Excel|first\.pt")
        self.assertIn(b'PRESERVE = "local customization"', bench)
        self.stage(bench, tune)
        listing = self.listing(self.bench)
        self.assertEqual(listing, self.listing(self.tune))
        self.assertEqual(listing.splitlines()[0], name)
        self.assertIn("sm_scale=0.08838834764831845", listing)
        self.assertIn("kv_splits=1", listing)
        self.assertIn("enable_lean=None", listing)
        for line in listing.splitlines()[1:]:
            self.assertTrue(line.startswith("    "))
            self.assertIn(len(line.split(", ")), (2, 3, 4))
        self.assertEqual((bench, tune), self.build(self.dest)[:2])

    def test_ragged_distributions_and_all_dumps(self):
        for index, lengths in enumerate(((3, 5), (5, 3), (3, 5), (2, 4), (4, 4), (3, 3))):
            dump(self.pt.parent / "nested" / f"{index}.pt", lengths, splits=(1, 4))
        bench, tune, report = self.build()
        self.assertEqual(len(report["new"]), 5)
        self.assertEqual(len(report["sources"]), 6)
        self.assertEqual(report["sources"][0]["case"], report["sources"][2]["case"])
        self.assertNotEqual(report["sources"][0]["case"], report["sources"][1]["case"])
        self.assertIn(b"torch.tensor(split_counts,", bench)
        self.assertIn(b"max_kv_splits: int = 1", bench)
        self.assertEqual(report, json.loads(json.dumps(report)))
        self.stage(bench, tune)
        self.assertIn("kv_splits=(1, 4)", self.listing(self.bench))
        self.assertEqual((bench, tune), self.build(self.dest)[:2])

    def test_incremental_migrate_only_legacy_and_reuse_alias(self):
        dump(self.pt)
        legacy = BENCH.replace("dict[str, DecodeCase] = {}",
                               'dict[str, DecodeCase] = {"alias": DecodeCase(2, 5, 4, 1, 8, 8, 9, '
                               'page_size=4, layout="hnd", kv_dtype="float8_e4m3fn")}')
        self.stage(legacy.encode(), (TUNE + "\nLOCAL = True\n").encode())
        bench, tune, report = self.build(self.dest)
        self.assertIn(b"LOCAL = True", tune)
        self.assertEqual(set(report["renames"]), {"step_1", "step_2", "step_4"})
        self.assertEqual(len(report["old"]), 4)
        self.assertEqual(list(report["new"]), [report["renames"]["step_1"]])
        self.assertEqual(report["new"][report["renames"]["step_1"]]["prefill_context"], 2)
        self.stage(bench, tune)
        dump(self.pt, lengths=(5, 5))
        self.assertEqual(list(self.build(self.dest)[2]["new"]), ["alias"])
        self.assertEqual((bench, tune), self.build(self.dest)[:2])
        dump(self.pt, lengths=(7, 7))
        (self.dest / self.tune).unlink()
        updated, restored, report = self.build(self.dest)
        self.assertNotIn(b"LOCAL = True", restored)
        self.assertIn(b"ctx_7", updated)
        self.assertEqual(len(report["old"]), 4)
        self.assertEqual(report["renames"], {})

    def test_existing_tune_without_bench(self):
        dump(self.pt)
        (self.dest / self.tune).write_text(TUNE + "\nLOCAL = True\n", encoding="utf-8")
        bench, tune, report = self.build(self.dest)
        self.assertIn(b"LOCAL = True", tune)
        self.assertIn(b"ctx_3", bench)
        self.assertEqual(report["old"], {})

    def test_remove_unused_readers_and_keep_unrelated_code(self):
        dump(self.pt)
        capture = '''"""Benchmark.
Inputs came from recorded dumps.
"""
import openpyxl

EXCEL_PATH = "archive.xlsx"


def _read_excel():
    return openpyxl.load_workbook(EXCEL_PATH)


def user_helper():
    return 7


'''
        (self.src / self.bench).write_text(capture + BENCH, encoding="utf-8")
        (self.src / self.tune).write_text("# PT names used for replay\n" + TUNE, encoding="utf-8")
        bench, tune, _ = self.build()
        self.assertNotRegex((bench + tune).decode(), r"(?i)recorded|excel|archive\.xlsx|openpyxl|replay")
        self.assertIn(b"def user_helper():", bench)
        self.stage(bench, tune)
        self.assertEqual(self.listing(self.bench), self.listing(self.tune))

    def test_keep_existing_static_case_name_and_append_without_reformatting(self):
        dump(self.pt)
        bench, tune, report = self.build()
        name = next(iter(report["new"]))
        bench = bench.replace(name.encode(), b"local_case")
        bench = bench.replace(b'"local_case": DecodeCase(', b'"local_case": DecodeCase(  # keep this')
        self.stage(bench, tune)
        self.assertEqual(list(self.build(self.dest)[2]["new"]), ["local_case"])
        dump(self.pt, lengths=(7, 7))
        updated, _, report = self.build(self.dest)
        self.assertEqual(list(report["old"]), ["local_case"])
        self.assertIn(b'"local_case": DecodeCase(  # keep this', updated)
        self.assertIn(b"ctx_7", updated)

    def test_colliding_custom_name_is_not_replaced(self):
        dump(self.pt)
        name = next(iter(self.build()[2]["new"]))
        existing = BENCH.replace("dict[str, DecodeCase] = {}",
                                 f'dict[str, DecodeCase] = {{"{name}": DecodeCase(1, 3, 1, 1, 8, 8, 9)}}')
        (self.src / self.bench).write_text(existing, encoding="utf-8")
        bench, _, report = self.build()
        self.assertIn(f'"{name}": DecodeCase(1, 3'.encode(), bench)
        distinct = next(iter(report["new"]))
        self.assertNotEqual(name, distinct)
        self.assertEqual(self.build()[2]["new"], report["new"])

    def test_no_guessing_for_absent_or_incompatible_inputs(self):
        with self.assertRaisesRegex(ValueError, "No matching"):
            self.build()
        dump(self.pt, entry="other")
        with self.assertRaisesRegex(ValueError, "No matching"):
            self.build()
        for kwargs in (dict(sinks=3), dict(kv_indices="6xi64=1"), dict(pages=1),
                       dict(splits=(0, 1)), dict(q="2x4x8xf16=0"), dict(unknown_argument=True)):
            with self.subTest(kwargs=kwargs):
                dump(self.pt, **kwargs)
                with self.assertRaisesRegex(ValueError, "first.pt"):
                    self.build()


if __name__ == "__main__":
    unittest.main()
