"""CPU-only checks for peak references in optimized benchmark packages."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import build_round
    import round_peaks as peaks
    import run_round as runner


def profile(identifier="a", *, name="example", arch="gfx938", cu=72, version="v1"):
    return {"run_id": identifier * 32, "build_id": identifier * 12, "environment": {
        "device": {"index": 0, "name": name, "arch": arch, "compute_units": cu},
        "runtime": {"backend": "hip", "triton": version},
    }}


def measured(run):
    device = run["environment"]["device"]
    metrics = {}
    for direction in ("read", "write"):
        metrics[f"hbm_{direction}"] = {
            "status": "ok", "method": "streaming_payload_median_gpu_events",
            "payload_bytes_per_pass": 1_000_000_000, "duration_ms": 0.5, "bandwidth_gb_s": 2000.0,
            "checksum_store_bytes_per_pass": 1000 if direction == "read" else 0,
        }
    for kind, dtype in peaks.TYPES.items():
        metrics[kind] = {
            "status": "ok", "method": "median_gpu_events", "flops_per_pass": 100_000_000_000,
            "operation": {"fp8_matmul": "torch._scaled_mm", "fp32_vector": "tl.fma"}.get(kind, "torch.mm"),
            "input_dtype": dtype[0], "duration_ms": 0.5, "tflops": 200.0,
        }
    return {
        "schema_version": 1, "timestamp_utc": "2026-12-01T12:34:56+00:00",
        "device": device, "hardware_id": peaks.hardware_peaks.hardware_id(device),
        "run_id": run["run_id"], "build_id": run["build_id"],
        "measurement_environment": run["environment"], "metrics": metrics,
    }


class RoundPeaksTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.initial = self.path / "input"
        self.root = self.path / "example-20261207120001"
        self.baseline = self.root / "baseline"
        (self.initial / "output").mkdir(parents=True)
        (self.baseline / "output").mkdir(parents=True)
        (self.baseline / "prof.sh").write_text("export HIP_VISIBLE_DEVICES=1,2\n")
        self.first = profile()
        self.report = measured(self.first)
        self.raw = self.initial / "output" / peaks.REPORT
        runner._write_json(self.raw, self.report)

    def prepare(self):
        plan = {"hardware_peaks": peaks.inherit_peaks(self.initial, self.initial, self.root, self.first)}
        runner._write_json(self.root / runner.ROUND, plan)
        return plan

    def finish(self, plan, run):
        runner._write_json(self.baseline / runner.PROFILE_RUN, run)
        record = peaks.finish_peaks(self.root, plan, run)
        runner._write_json(self.root / runner.RESULTS, {
            "baseline_run_id": run["run_id"], "hardware_peaks": record,
            "descriptor_sha256": runner._file_digest(self.root / runner.ROUND),
        })
        return record

    def test_raw_evidence_survives_multiple_transfers_and_new_build_ids(self):
        original = self.raw.read_bytes()
        self.assertEqual(peaks.load_peaks(self.initial, self.first)["source"], "current")
        plan = self.prepare()
        with patch.object(peaks.hardware_peaks, "collect") as collect:
            self.finish(plan, profile("b", name="another display name"))
            collect.assert_not_called()
        data = peaks.load_peaks(self.root, profile("c"))
        self.assertEqual(data["source"], "inherited")
        self.assertEqual(data["run_id"], self.first["run_id"])
        self.assertEqual(data["build_id"], self.first["build_id"])
        self.assertEqual(data["sha256"], sha256(original).hexdigest())
        next_round = self.path / "second"
        next_round.mkdir()
        reference = peaks.inherit_peaks(self.root, self.baseline, next_round, profile("c"))
        self.assertEqual(reference, plan["hardware_peaks"])
        self.assertEqual((next_round / peaks.REPORT).read_bytes(), original)

    def test_wrong_source_identity_or_digest_and_missing_file_require_measurement(self):
        for changes in ({"run_id": "f" * 32}, {"build_id": "e" * 12}, {"hardware_id": "gfx936_cu72"},
                        {"measurement_environment": profile(version="other")["environment"]}):
            with self.subTest(changes=changes):
                runner._write_json(self.raw, {**self.report, **changes})
                with self.assertRaises(ValueError):
                    peaks.load_peaks(self.initial, self.first)
                self.assertEqual(self.prepare()["hardware_peaks"]["source"], "unavailable")
        runner._write_json(self.raw, self.report)
        plan = self.prepare()
        (self.root / peaks.REPORT).write_bytes(self.raw.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            peaks.load_peaks(self.root, self.first)
        run = profile("b")
        with patch.object(peaks.hardware_peaks, "collect", return_value=measured(run)) as collect:
            self.assertEqual(self.finish(plan, run)["source"], "remeasured")
            collect.assert_called_once()
        self.raw.unlink()
        self.assertEqual(self.prepare()["hardware_peaks"]["source"], "unavailable")

    def test_remeasure_on_hardware_or_runtime_change_and_reuse_in_next_round(self):
        for env in ({"cu": 80}, {"arch": "gfx936"}, {"version": "v2"}):
            plan, run = self.prepare(), profile("d", **env)
            with self.subTest(env=env), patch.object(peaks.hardware_peaks, "collect", return_value=measured(run)) as collect:
                self.finish(plan, run)
                collect.assert_called_once()
                self.assertEqual(collect.call_args.args[1]["HIP_VISIBLE_DEVICES"], "1,2")
                data = peaks.load_peaks(self.root, run)
                self.assertEqual(data["source"], "remeasured")
                self.assertEqual(data["run_id"], run["run_id"])
                self.assertEqual(data["hardware_id"], measured(run)["hardware_id"])
                original = self.root / f"hardware-peaks-{runner._file_digest(self.raw)}.json"
                self.assertEqual(original.read_bytes(), self.raw.read_bytes())
                with self.assertRaises(ValueError):
                    peaks.load_peaks(self.root, self.first)
                next_round = self.path / "next"
                next_round.mkdir(exist_ok=True)
                meta = peaks.inherit_peaks(self.root, self.baseline, next_round, run)
                self.assertEqual(meta["report"]["sha256"], data["sha256"])

    def test_corrupt_metrics_are_not_used_and_partial_remeasurement_keeps_evidence(self):
        self.report["metrics"]["hbm_read"]["duration_ms"] = 0
        self.report["metrics"]["fp8_matmul"]["input_dtype"] = "torch.float16"
        del self.report["metrics"]["fp32_vector"]
        runner._write_json(self.raw, self.report)
        data = peaks.load_peaks(self.initial, self.first)
        for kind in ("hbm_read", "fp8_matmul", "fp32_vector"):
            self.assertEqual(data["metrics"][kind]["status"], "failed")
        plan, run = self.prepare(), profile("b")
        new = measured(run)
        new["metrics"]["bf16_matmul"] = {"status": "failed", "reason": "OOM"}
        new["metrics"]["fp8_matmul"] = {"status": "unsupported", "reason": "unsupported backend"}
        with patch.object(peaks.hardware_peaks, "collect", return_value=new):
            self.finish(plan, run)
        metrics = peaks.load_peaks(self.root, run)["metrics"]
        self.assertEqual(metrics["fp8_matmul"]["status"], "unsupported")
        self.assertEqual(metrics["bf16_matmul"]["origin"]["sha256"], runner._file_digest(self.raw))
        self.assertEqual(metrics["hbm_read"]["status"], "ok")
        self.assertEqual(metrics["fp32_vector"]["status"], "ok")
        next_round = self.path / "next"
        next_round.mkdir()
        new_plan = {"hardware_peaks": peaks.inherit_peaks(self.root, self.baseline, next_round, run)}
        runner._write_json(next_round / runner.ROUND, new_plan)
        self.assertEqual(peaks.load_peaks(next_round, run)["metrics"]["bf16_matmul"]["status"], "ok")
        with patch.object(peaks.hardware_peaks, "collect") as collect:
            peaks.finish_peaks(next_round, new_plan, profile("c"))
            collect.assert_not_called()

    def test_old_package_without_reference_and_unrelated_measurement_runtime(self):
        runner._write_json(self.root / runner.ROUND, {})
        run = profile("c")
        with patch.object(peaks.hardware_peaks, "collect", return_value=measured(run)) as collect:
            self.assertEqual(self.finish({}, run)["source"], "remeasured")
            collect.assert_called_once()
        self.assertEqual(peaks.load_peaks(self.root, run)["hardware_id"], "gfx938_cu72")
        with patch.object(peaks.hardware_peaks, "collect", return_value=measured(profile("c", version="other"))):
            record = self.finish({}, run)
        self.assertEqual(record["source"], "unavailable")
        self.assertIn("runtime differs", record["reason"])
        with self.assertRaises(FileNotFoundError):
            peaks.load_peaks(self.root, run)

    def test_current_report_wins_and_measurement_failure_is_nonfatal(self):
        plan, run = self.prepare(), profile("b")
        runner._write_json(self.baseline / "output" / peaks.REPORT, measured(run))
        with patch.object(peaks.hardware_peaks, "collect") as collect:
            self.assertEqual(self.finish(plan, run)["source"], "current")
            collect.assert_not_called()
        (self.baseline / "output" / peaks.REPORT).unlink()
        with patch.object(peaks.hardware_peaks, "collect", side_effect=RuntimeError("device offline")):
            unavailable = self.finish({}, run)
        self.assertIn("device offline", unavailable["reason"])
        self.assertEqual(unavailable["source"], "unavailable")
        with self.assertRaises(FileNotFoundError):
            peaks.load_peaks(self.root, run)

    def test_packaged_helpers_and_profile_level_override_in_delivery_and_return(self):
        seed = peaks.inherit_peaks(self.initial, self.initial, self.root, self.first)
        plan = dict(hardware_peaks=seed, schema_version=1, phase="round", round_id=self.root.name,
                    profile_baseline=True, profile_level=2, candidates=["example"],
                    case_modes={"baseline": "native", "example": "native"})
        build_round._write_phase(self.root, plan, None)
        (self.baseline / "inputs").mkdir()
        (self.baseline / "inputs/x.pt").write_bytes(b"test")
        runner._write_json(self.baseline / runner.MANIFEST, {"pt_path": "inputs/x.pt"})
        with patch.object(runner, "_register_manual_candidates", return_value=plan), \
                patch.object(runner, "_run_benchmark_round") as run:
            runner.run_round(self.root)
            self.assertEqual(run.call_args.kwargs["profile_level"], 2)
            runner.run_round(self.root, profile_level=1)
            self.assertEqual(run.call_args.kwargs["profile_level"], 1)
        for name in ("delivery.zip", "return.zip"):
            if name == "return.zip":
                self.finish(plan, profile("b"))
            with ZipFile(runner.write_round_zip(self.root, self.path / name)) as archive:
                for helper in ("hardware_peaks.py", "compute_peaks.py", "hbm_peaks.py", "profile_environment.py",
                               "round_peaks.py", "hbm_bandwidth.py"):
                    self.assertIn(f"{self.root.name}/{helper}", archive.namelist())
                self.assertEqual(archive.read(f"{self.root.name}/{peaks.REPORT}"), self.raw.read_bytes())
