"""Exercise the compute measurements with CPU-only substitutes."""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import compute_peaks as peaks


class ComputePeakTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(
            bfloat16="bf16", float16="fp16", float32="fp32",
            float8_e4m3fn="fp8", float8_e4m3fnuz="fp8_uz",
            randn=Mock(), empty=Mock(), ones=Mock(), mm=Mock(), _scaled_mm=Mock(),
            rand=Mock(), empty_like=Mock(), cuda=Mock(),
        )
        modules = patch.dict(sys.modules, torch=self.torch)
        modules.start()
        self.addCleanup(modules.stop)

    def test_time_uses_gpu_events_and_excludes_warmup(self):
        cuda, launch = self.torch.cuda, Mock()
        event = cuda.Event.return_value
        event.elapsed_time.side_effect = range(peaks.TIMED_PASSES, 0, -1)
        self.assertEqual(peaks.median_ms(launch), (peaks.TIMED_PASSES + 1) / 2)
        self.assertEqual(launch.call_count, peaks.WARMUP_PASSES + peaks.TIMED_PASSES)
        self.assertEqual(cuda.Event.call_count, 2 * peaks.TIMED_PASSES)
        cuda.Event.assert_called_with(enable_timing=True)
        self.assertEqual(event.record.call_count, 2 * peaks.TIMED_PASSES)
        self.assertEqual(cuda.synchronize.call_count, 2)
        for invalid in (math.inf, math.nan, 0, -1):
            event.elapsed_time.side_effect = [invalid] + [1.0] * (peaks.TIMED_PASSES - 1)
            with self.assertRaisesRegex(ValueError, "durations"):
                peaks.median_ms(launch)

    def test_matrix_reports_fastest_throughput_by_dtype(self):
        for kind, dtype in (("bf16_matmul", "bf16"), ("fp16_matmul", "fp16")):
            self.torch.mm.reset_mock()
            durations = iter([1.0, 4.0])

            def timed(launch):
                launch()
                return next(durations)

            with self.subTest(kind=kind), patch.object(peaks, "MATRIX_SIZES", (1000, 2000)), \
                    patch.object(peaks, "median_ms", timed):
                result = peaks.measure(kind)
                self.assertEqual(self.torch.mm.call_count, 2)
                self.assertEqual(result["input_dtype"], dtype)
                self.assertEqual(result["output_dtype"], dtype)
                self.assertEqual(result["n"], 2000)
                self.assertEqual(result["flops_per_pass"], 16_000_000_000)
                self.assertEqual(result["tflops"], 4.0)
                json.dumps(result, allow_nan=False)

    def test_no_bf16_emulation(self):
        self.torch.cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(peaks.UnsupportedError, "native BF16"):
            peaks.measure("bf16_matmul")
        self.torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        self.torch.mm.assert_not_called()

    def test_size_failure_preserves_fastest_successful_measurement(self):
        for error, status in ((RuntimeError("out of memory"), "failed"),
                              (RuntimeError("gemm size not supported"), "unsupported")):
            with self.subTest(status=status), patch.object(peaks, "MATRIX_SIZES", (1000, 2000, 3000)), \
                    patch.object(peaks, "median_ms", side_effect=[1.0, 4.0, error]):
                report = peaks.measure("fp16_matmul")
                self.assertEqual(report["n"], 2000)
                self.assertEqual(report["tflops"], 4.0)
                failure, = report["failed_attempts"]
                self.assertEqual(failure["n"], 3000)
                self.assertEqual(failure["status"], status)
                self.assertIn(str(error), failure["reason"])
                json.dumps(report, allow_nan=False)

    def test_fp8_retries_both_encodings_and_preserves_runtime_failure(self):
        for detail in ("requires compute capability >= 9.0", "requires gfx942 or later",
                       "is only supported on ROCm MI300+", "requires Float8_e4m3fnuz"):
            error = RuntimeError(f"torch._scaled_mm {detail}")
            with self.subTest(detail=detail), patch.object(peaks, "MATRIX_SIZES", (512,)), \
                    patch.object(peaks, "median_ms", side_effect=[error, error]):
                with self.assertRaises(peaks.UnsupportedError) as caught:
                    peaks.measure("fp8_matmul")
                self.assertIn("torch.float8_e4m3fnuz", str(caught.exception))
                self.assertIn(detail, str(caught.exception))

        with patch.object(peaks, "median_ms", side_effect=[
                RuntimeError("kernel launch failed"), RuntimeError("only supported on GPU"),
                RuntimeError("out of memory"), NotImplementedError("unavailable")]):
            with self.assertRaisesRegex(RuntimeError, "out of memory") as caught:
                peaks.measure("fp8_matmul")
            self.assertNotIsInstance(caught.exception, peaks.UnsupportedError)
            self.assertIn("kernel launch failed", str(caught.exception))
            self.assertIn("unavailable", str(caught.exception))

    def test_fp8_uses_scaled_gemm_with_fp8_operands_and_no_fp16_fallback(self):
        def timed(launch):
            launch()
            return 2.0

        torch = self.torch
        torch._scaled_mm.side_effect = [RuntimeError("float8_e4m3fn unsupported"), None]
        with patch.object(peaks, "MATRIX_SIZES", (1024,)), patch.object(peaks, "median_ms", timed):
            report = peaks.measure("fp8_matmul")
            self.assertEqual(report["input_dtype"], "fp8_uz")
            self.assertEqual(report["output_dtype"], torch.bfloat16)
            self.assertEqual(report["failed_attempts"][0]["status"], "unsupported")
            self.assertEqual(torch._scaled_mm.call_count, 2)
            torch.randn.return_value.to.assert_called_with(torch.float8_e4m3fnuz)
            torch.randn.return_value.to.return_value.t.assert_called_with()
            torch.mm.assert_not_called()
            torch._scaled_mm.side_effect = NotImplementedError("no FP8 support")
            with self.assertRaisesRegex(peaks.UnsupportedError, "no FP8 support"):
                peaks.measure("fp8_matmul")
            torch._scaled_mm.side_effect = RuntimeError("out of memory")
            with self.assertRaisesRegex(RuntimeError, "out of memory") as caught:
                peaks.measure("fp8_matmul")
            self.assertNotIsInstance(caught.exception, peaks.UnsupportedError)
            del torch._scaled_mm
            with self.assertRaisesRegex(peaks.UnsupportedError, "_scaled_mm"):
                peaks.measure("fp8_matmul")

    def test_vector_executes_counted_fmas_on_a_representative_lane(self):
        class Kernel:
            def __init__(self, function):
                self.function = function

            def __getitem__(self, grid):
                return lambda *args, num_warps: self.function(*args)

        tl = SimpleNamespace(
            constexpr=int, float32=float, program_id=lambda _: 0, arange=lambda *_: 0,
            load=lambda _: 0.75, store=Mock(), full=lambda shape, value, dtype: value,
            static_range=range, fma=Mock(side_effect=lambda x, y, z: x * y + z),
        )
        self.torch.cuda.get_device_properties.return_value.multi_processor_count = 72
        self.torch.rand.return_value = self.torch.empty_like.return_value = 0
        self.torch.cuda.Event.return_value.elapsed_time.return_value = 1.0
        modules = {"triton": SimpleNamespace(language=tl, jit=Kernel), "triton.language": tl}
        with patch.dict(sys.modules, modules), patch.object(peaks, "WARMUP_PASSES", 0), \
                patch.object(peaks, "TIMED_PASSES", 1):
            result = peaks.measure("fp32_vector")
            self.assertEqual(tl.fma.call_count, result["fmas_per_element"])
            self.assertTrue(math.isfinite(tl.store.call_args.args[1]))
            self.assertEqual(result["flops_per_pass"], 2 * result["elements"] * tl.fma.call_count)
            self.torch.mm.assert_not_called()
            self.torch._scaled_mm.assert_not_called()
            del tl.fma
            with self.assertRaises(peaks.UnsupportedError):
                peaks.measure("fp32_vector")
