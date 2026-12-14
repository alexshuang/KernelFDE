import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
SPEC = importlib.util.spec_from_file_location("kernelfde_bench_runner", ASSETS / "bench_one_batch_runner.py")
runner = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    SPEC.loader.exec_module(runner)

BENCH_NAME = "fake_sglang_bench"
TRACKER_NAME = "fake_sglang_tracker"
TRITON_ATTN_MODULE = "sglang.kernels.ops.attention.decode_attention"
DECODE_TARGET = f"{TRITON_ATTN_MODULE}:decode_attention_fwd"
MOE_MODULE = "fake_sglang_moe"
MOE_TARGET = f"{MOE_MODULE}:permute_experts"
TRITON_MAPPING = {"backend": "triton", "target": DECODE_TARGET, "sampling": "power_of_2"}


class Indptr:
    ndim = 1

    def __init__(self, offsets):
        self.offsets = offsets
        self.shape = (len(offsets),)

    def numel(self):
        return len(self.offsets)

    def __getitem__(self, key):
        return Indptr(self.offsets[key])

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.offsets


def tensor(rows):
    return SimpleNamespace(shape=(rows, 4, 16), dtype="bfloat16", stride=lambda: (64, 16, 1))


class RunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dump_root = root / "new-dumps"
        self.called_cli = []
        self.calls = []
        self.dumps = []
        self.kernel = SimpleNamespace(decode_attention_fwd=self.decode_attention_fwd)
        self.moe = SimpleNamespace(permute_experts=self.permute_experts)
        self.tritonx = SimpleNamespace(dump_inputs=self.dump_inputs)
        self.model_runner = SimpleNamespace(page_size=64)
        self.bench = ModuleType(BENCH_NAME)
        module_file = root / f"{BENCH_NAME}.py"
        module_file.write_text(
            f"from {TRACKER_NAME} import cli_main\n\nif __name__ == '__main__':\n    cli_main()\n",
            encoding="utf-8",
        )
        self.bench.__spec__ = importlib.util.spec_from_file_location(BENCH_NAME, module_file)
        self.bench.extend = self.extend
        self.bench.decode = self.decode
        self.bench.latency_test_run_once = self.run_once

        def cli_main():
            self.called_cli.append(sys.argv[1:])
            stage = sys.argv[sys.argv.index("--profile-stage") + 1]
            self.bench.latency_test_run_once(profile=False, profile_stage=stage)
            self.bench.latency_test_run_once(profile=True, profile_stage=stage)

        cli_main.__module__ = BENCH_NAME
        self.bench.cli_main = cli_main

    def decode_attention_fwd(self, q, kv_indptr, k_buffer, v_buffer):
        return None

    def permute_experts(self, phase, step, measured):
        return None

    def extend(self, reqs, model_runner):
        self.moe.permute_experts("prefill", 0, self.measured)

    def decode(self, step):
        seq_len = 8 + step + 1
        self.kernel.decode_attention_fwd(tensor(2), Indptr([0, seq_len, 2 * seq_len]), tensor(64), tensor(64))
        self.moe.permute_experts("decode", step, self.measured)

    def run_once(self, *, profile, profile_stage):
        self.measured = profile
        self.calls.append((profile, profile_stage))
        self.bench.extend([], self.model_runner)
        for step in range(4):
            self.bench.decode(step)

    def dump_inputs(self, target, *, sampling="all", compress_all=False):
        calls = 0

        def write(*args, **kwargs):
            nonlocal calls
            calls += 1
            if sampling == "all" or calls & (calls - 1) == 0:
                self.dumps.append((target.__name__, sampling, calls, args))
                directory = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs"
                directory.mkdir(parents=True, exist_ok=True)
                (directory / f"{target.__name__}-{calls}.pt").write_bytes(b"fixture")
            return target(*args, **kwargs)

        return write

    @contextlib.contextmanager
    def prepare(self, *, stage="decode", backend="triton", mappings=(), allow_tritonx=False, **settings):
        arguments = ["--profile", "--profile-stage", stage, "--batch-size", "2", "--input-len", "8", "--output-len", "5"]
        environment = {
            "BENCH_DUMP_TARGETS": json.dumps(list(mappings)),
            "TRITON_DUMP_DIR": str(self.dump_root),
            **settings,
        }
        modules = {
            BENCH_NAME: self.bench, TRITON_ATTN_MODULE: self.kernel, MOE_MODULE: self.moe,
            TRACKER_NAME: SimpleNamespace(cli_main=self.bench.cli_main),
            "triton": SimpleNamespace(jit=object()),
            "tritonx": self.tritonx if allow_tritonx else None,
        }
        original_extend = self.bench.extend
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.dict(sys.modules, modules),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as diagnostics,
        ):
            yield [BENCH_NAME, stage, backend, *arguments], output, diagnostics
            self.assertEqual(self.bench.extend, original_extend)

    def test_plain_triton_and_fa3_do_not_import_tritonx(self):
        for backend in ("triton", "fa3"):
            with self.subTest(backend=backend), self.prepare(backend=backend) as (argv, _, _):
                runner.main(argv)
                self.assertEqual(self.called_cli[-1], argv[3:])
        self.assertEqual(len(self.called_cli), 2)
        self.assertFalse(self.dump_root.exists())

    def test_triton_uses_the_configured_power_of_two_capture(self):
        with self.prepare(mappings=[TRITON_MAPPING], allow_tritonx=True) as (argv, output, _):
            runner.main(argv)
        self.assertEqual(self.calls, [(False, "decode"), (True, "decode")])
        self.assertIn("live KV length 12", output.getvalue())
        self.assertEqual(
            [(name, sampling, call) for name, sampling, call, _ in self.dumps],
            [("decode_attention_fwd", "power_of_2", step) for step in (1, 2, 4)],
        )
        self.assertEqual(len(list(self.dump_root.glob("decode-*/inputs/decode_attention_fwd-*.pt"))), 3)

    def test_fa3_warns_and_runs_without_capture_for_a_triton_only_mapping(self):
        with self.prepare(backend="fa3", mappings=[TRITON_MAPPING]) as (argv, output, diagnostics):
            runner.main(argv)
            report = (output.getvalue() + diagnostics.getvalue()).lower()
        self.assertIn("fa3", report)
        self.assertIn("capture", report)
        self.assertEqual(self.called_cli, [argv[3:]])
        self.assertFalse(self.dump_root.exists())

    def test_explicit_capture_without_a_matching_target_stops_before_benchmark(self):
        with self.prepare(backend="fa3", mappings=[TRITON_MAPPING], DUMP_INPUTS="1") as (argv, _, _):
            with self.assertRaisesRegex(runner.RunnerError, "(?i)target"):
                runner.main(argv)
        self.assertEqual(self.called_cli, [])
        self.assertFalse(self.dump_root.exists())

    def test_explicit_custom_moe_target_captures_only_measured_prefill(self):
        shadowed = {**TRITON_MAPPING, "backend": "fa3"}
        with self.prepare(
            stage="prefill", backend="fa3", mappings=[shadowed], allow_tritonx=True, DUMP_TARGET=MOE_TARGET,
        ) as (argv, _, _):
            runner.main(argv)
        self.assertEqual(self.calls, [(False, "prefill"), (True, "prefill")])
        self.assertEqual(self.dumps, [("permute_experts", "all", 1, ("prefill", 0, True))])
        self.assertEqual(len(list(self.dump_root.glob("prefill-*/inputs/permute_experts-*.pt"))), 1)

    def test_opt_out_takes_precedence_over_a_dump_target(self):
        with self.prepare(mappings=[TRITON_MAPPING], DUMP_INPUTS="0", DUMP_TARGET=MOE_TARGET) as (argv, _, _):
            runner.main(argv)
        self.assertEqual(self.called_cli, [argv[3:]])
        self.assertFalse(self.dump_root.exists())


if __name__ == "__main__":
    unittest.main()
