"""CPU checks for the device key, fault isolation, and HBM payload accounting."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import hardware_peaks as peaks


class HardwarePeakTests(unittest.TestCase):
    device = {"name": "BW1100", "arch": "gfx938", "compute_units": 72, "index": 0}

    def test_arch_and_units_are_both_required_and_sufficient(self):
        key = peaks.hardware_id(self.device)
        self.assertEqual(key, "gfx938_cu72")
        peaks._check_device(key, dict(self.device, name="another alias", index=1))
        for change in ({"arch": "gfx936"}, {"compute_units": 80}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "differs"):
                peaks._check_device(key, {**self.device, **change})

    def test_incomplete_metadata_does_not_use_the_name_or_start_measurement(self):
        for device in ({}, {"name": "BW1100"}, {"arch": "gfx938"}, {"compute_units": 72},
                       dict(self.device, compute_units=True), dict(self.device, compute_units=0),
                       dict(self.device, arch=""), dict(self.device, arch="None")):
            with self.subTest(device=device), patch.object(peaks.subprocess, "run") as launch, \
                    patch.object(sys, "stderr"):
                report = peaks.collect({"environment": {"device": device}, "run_id": "r", "build_id": "b"}, {})
                launch.assert_not_called()
                self.assertIsNone(report["hardware_id"])
                self.assertEqual(set(report["metrics"]), set(peaks.METRICS))
                for item in report["metrics"].values():
                    self.assertEqual(item["status"], "failed")
                    self.assertTrue(item["reason"])

    def test_driver_abort_preserves_completed_results_and_resumes_next_item(self):
        def worker(command, *, cwd, **kwargs):
            if "hbm_read" in command:
                (cwd / "hbm_read").write_text('{"status":"ok","bandwidth_gb_s":600}')
                (cwd / "current").write_text("hbm_write")
                return subprocess.CompletedProcess(command, -6, stderr=b"device error")
            self.assertEqual(command[-4:], list(peaks.METRICS[2:]))
            self.assertNotIn("hbm_write", command)
            self.assertNotIn("hbm_read", command)
            for kind in peaks.METRICS[2:]:
                (cwd / kind).write_text('{"status":"ok","tflops":40}')
            return subprocess.CompletedProcess(command, 0, stderr=b"")

        with patch.object(peaks.subprocess, "run", side_effect=worker) as launch:
            metrics, _ = peaks._run_suite(self.device, "gfx938_cu72", {})
        self.assertEqual(launch.call_count, 2)
        self.assertEqual(metrics["hbm_read"]["bandwidth_gb_s"], 600)
        self.assertEqual(metrics["hbm_write"], {"status": "failed", "reason": "device error"})
        self.assertEqual(metrics["fp32_vector"]["tflops"], 40)

    def test_hbm_alignment_median_selection_and_decimal_units(self):
        torch, kernel = Mock(), Mock()
        torch.cuda.get_device_properties.return_value = SimpleNamespace(l2_cache_size=1024)
        tl = SimpleNamespace(constexpr=int)
        triton = SimpleNamespace(jit=lambda _: kernel, language=tl)
        modules = {"torch": torch, "triton": triton, "triton.language": tl}
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
            import hbm_peaks as hbm

        payload = 512 * 1024**2
        self.assertEqual(hbm._working_set(0), payload)
        self.assertEqual(hbm._working_set(payload // 4 + 1), payload + 16384 * 4)
        with self.assertRaises(ValueError):
            hbm._working_set(2**31)
        for kind in ("hbm_read", "hbm_write"):
            with self.subTest(kind=kind), patch.object(hbm, "median_ms", side_effect=[
                    3.0, 1.5, RuntimeError("unsupported block size")]):
                metric = hbm.measure(kind)
                self.assertEqual(metric["block_elements"], 8192)
                self.assertEqual(metric["failed_attempts"][0]["block_elements"], 16384)
                self.assertEqual(metric["duration_ms"], 1.5)
                self.assertEqual(metric["payload_bytes_per_pass"], payload)
                self.assertAlmostEqual(metric["bandwidth_gb_s"], payload / 1_500_000)
                expected = payload // 8192 if kind == "hbm_read" else 0
                self.assertEqual(metric["checksum_store_bytes_per_pass"], expected)
                json.dumps(metric, allow_nan=False)
