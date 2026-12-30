import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"
sys.path.insert(0, str(SCRIPTS))
import optimization_log as journal
import peak_analysis as analysis


DEVICE = {"arch": "gfx938", "compute_units": 72, "name": "test"}
HW = "gfx938_cu72"
ROW = {"row": 2, "kernel": "K", "dispatch": "8", "duration_us": 100}
PEAKS = {
    "hbm_read": {"status": "ok", "bandwidth_gb_s": 2000},
    "hbm_write": {"status": "ok", "bandwidth_gb_s": 1000},
    "bf16_matmul": {"status": "ok", "tflops": 400},
}
MODEL = {"kernel": "K", "bound": "memory", "advice": "continue", "basis": "valid tokens", "reason": "waits",
         "work": {"hbm_read": 50_000_000, "hbm_write": 10_000_000, "bf16_matmul": 4_000_000_000}}
XCD = [["BF16 OPs", "OPs", "5000000000"], ["MMOP FLOPs(BF16)", "GFLOPs/s", "50000"],
       ["mmop_flops_bf16_pop", "%", "10"], ["L2_Fabric-HBM Read", "Req", "900000"],
       ["L2_Fabric-Read Size", "Bytes", "64000000"], ["L2_Fabric-HBM Write", "Bytes", "12000000"]]


def evaluate(model=MODEL, rows=XCD, peaks=PEAKS):
    return analysis.evaluate([ROW], [model], peaks, HW, {"K": rows})[0]


class PeakAnalysisTests(unittest.TestCase):
    def test_useful_work_and_counters_are_separate(self):
        result = evaluate()
        data = result["resources"]
        self.assertEqual(result["measured_roof"]["pct"], 25)
        self.assertEqual(result["measured_roof"]["dominant"], "memory")
        self.assertIsNone(result["theoretical_roof"])
        self.assertEqual(data["hbm_read"]["ideal_us"], 25)
        self.assertNotIn("hardware", data["hbm_read"])
        self.assertEqual(data["hbm_write"]["hardware_measured_pct"], 12)
        self.assertEqual(data["bf16_matmul"]["effective"], 40)
        self.assertEqual(data["bf16_matmul"]["hardware"], 50)
        self.assertEqual(data["bf16_matmul"]["measured_pct"], 10)
        self.assertEqual(data["bf16_matmul"]["hardware_measured_pct"], 12.5)
        self.assertEqual(data["bf16_matmul"]["theoretical_pct"], 8)
        self.assertEqual(data["bf16_matmul"]["hardware_theoretical_pct"], 10)

    def test_compute_bound_and_validated_specification(self):
        spec = dict(value=500, hardware_id=HW, unit="TFLOP/s", source="device specification")
        model = dict(MODEL, bound="compute", work={"bf16_matmul": 60_000_000_000},
                     theoretical={"bf16_matmul": spec})
        result = evaluate(model, rows=[])
        self.assertEqual(result["theoretical_roof"]["dominant"], "compute")
        self.assertEqual(result["theoretical_roof"]["pct"], 120)
        self.assertEqual(result["measured_roof"]["pct"], 150)
        for change in ({"value": 0}, {"hardware_id": "gfx938_cu70"}, {"source": ""}, {"unit": "GB/s"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(dict(model, theoretical={"bf16_matmul": dict(spec, **change)}))

    def test_no_guess_when_missing_inconsistent_or_ambiguous(self):
        partial = dict(PEAKS, hbm_read={"status": "failed", "reason": "no result"})
        for rows in ([], XCD + XCD[:1], XCD[:1] + XCD[2:], XCD[:1] + [[*XCD[1][:2], "50"]] + XCD[2:]):
            data = evaluate(rows=rows, peaks=partial)
            self.assertIsNone(data["measured_roof"])
            self.assertNotIn("hardware", data["resources"]["bf16_matmul"])
            self.assertNotIn("theoretical_pct", data["resources"]["bf16_matmul"])
        self.assertEqual(evaluate(dict(MODEL, work={}))["resources"], {})

    def test_dispatch_identity_and_coverage(self):
        durations = [ROW, dict(ROW, row=3, dispatch="9")]
        a, b = dict(MODEL, dispatch="8"), dict(MODEL, dispatch="9")
        for invalid in ([MODEL], [a], [a, a], [a, dict(b, work={"hbm_read": -1})]):
            with self.assertRaises(ValueError):
                analysis.evaluate(durations, invalid, PEAKS, HW, {})
        self.assertEqual(len(analysis.evaluate(durations, [a, b], PEAKS, HW, {})), 2)

    def test_journal_imports_evidence_and_binds_the_derived_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, output = root / "log.md", root / "output"
            output.mkdir()
            manifest = dict(schema_version=1, operator="O", entry="O", build_sha256="1"*64,
                            build_id="1"*12, code_sha256="2"*64, pt_sha256="3"*64)
            source = json.dumps(manifest).encode()
            (root / "profile-manifest.json").write_bytes(source)
            env = {"device": DEVICE, "runtime": {"triton": "test"}}
            run = dict(manifest, environment=env, manifest_sha256=hashlib.sha256(source).hexdigest(), run_id="a"*32)
            (output / "profile-run.json").write_text(json.dumps(run))
            data = dict(schema_version=1, device=DEVICE, hardware_id=HW, measurement_environment=env,
                        timestamp_utc="2026-01-01T00:00:00Z", build_id=manifest["build_id"], run_id=run["run_id"],
                        metrics={"hbm_read": dict(status="ok", bandwidth_gb_s=2000, payload_bytes_per_pass=2_000_000_000,
                                                  checksum_store_bytes_per_pass=4, duration_ms=1,
                                                  method="streaming_payload_median_gpu_events")})
            (output / "hardware-peaks.json").write_text(json.dumps(data))
            (output / "dispatch_summary.csv").write_text("Dispatch ID,Kernel,XCD,Duration [ms]\n8,K,0,0.1\n")
            xcd = output / "K_metrics_xcd_0.csv"
            xcd.write_text("\n".join(",".join(row) for row in XCD))
            report = {"correctness": {"status": "unverified"}, "performance": [MODEL],
                      "metrics": [dict(source="xcompute", kernel="K", launch="main", case="pt", protocol="test",
                                       value=0.1, unit="ms", evidence=dict(path="output/dispatch_summary.csv",
                                                                           row=2, field="Duration [ms]"))]}
            with patch.object(journal, "load_verified", return_value=manifest):
                with self.assertRaisesRegex(ValueError, "report.performance"):
                    journal.ingest(log, root, {k: v for k, v in report.items() if k != "performance"})
                event = journal.ingest(log, root, report)
                self.assertEqual(event, journal.ingest(log, root, report))
                self.assertEqual(event["peak_analysis"]["reference"]["run_id"], run["run_id"])
                self.assertIn("output/K_metrics_xcd_0.csv", event["artifacts"])
                self.assertIn("8.00%", log.read_text(encoding="utf-8"))
                self.assertIn("25.00%", log.read_text(encoding="utf-8"))
                linked = journal.append(log, dict(type="analysis", operator="O", build_sha256="1"*64,
                                                  run_id=run["run_id"], text="summary"))
                self.assertEqual(linked["peak_analysis"], event["peak_analysis"])
                xcd.write_text("wrong")
                with self.assertRaisesRegex(ValueError, "different return"):
                    journal.ingest(log, root, report)

    def test_round_lookup_and_ambiguous_xcd_keep_effective_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "round.json").write_text("{}")
            case = root / "candidates" / "a"
            output = case / "output"
            output.mkdir(parents=True)
            (output / "K_metrics_xcd_1.csv").touch()
            run = {"environment": {"device": DEVICE}}
            with patch("round_peaks.load_peaks", side_effect=FileNotFoundError("missing peaks")) as load:
                for other in (False, True):
                    if other:
                        (output / "K_metrics_xcd_0.csv").touch()
                    data = analysis.analyze(case, run, [dict(ROW, xcd="0")], [MODEL], lambda _: XCD)
                    load.assert_called_with(root, run)
                    resource = data["dispatches"][0]["resources"]["bf16_matmul"]
                    self.assertEqual(resource, {"work": 4_000_000_000, "unit": "TFLOP/s", "effective": 40,
                                                "gap": "无匹配实测峰值"})
                    self.assertIn("missing peaks", analysis.markdown(data))


if __name__ == "__main__":
    unittest.main()
