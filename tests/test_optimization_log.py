import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts/optimization_log.py"
SPEC = importlib.util.spec_from_file_location("optimization_log", SCRIPT)
journal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(journal)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def report(value=100, unit="us", correctness="passed", launch="stage1/0"):
    return {
        "correctness": {"status": correctness, "evidence": "reference check for the profiled PT"},
        "metrics": [{
            "source": "xcompute", "kernel": "stage1", "launch": launch, "protocol": "xprof-sqtt",
            "case": "pt", "value": value, "unit": unit,
            "evidence": {"path": "output/summary.csv", "row": 2, "field": "duration"},
        }],
    }


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.log = self.root / "优化日志.md"
        patcher = patch.object(journal, "load_verified", lambda root: json.loads((root / "profile-manifest.json").read_text()))
        patcher.start()
        self.addCleanup(patcher.stop)

    def workspace(self, name, *, proposal=None, comparison=None, device="gfx938", pt="input", parent=None):
        root = self.root / name
        (root / "output").mkdir(parents=True)
        build = digest(name)
        manifest = {
            "schema_version": 1, "operator": "decode_attention", "entry": "decode_attention_fwd",
            "code_sha256": digest(f"code:{name}"), "pt_sha256": digest(pt),
            "build_sha256": build, "build_id": build[:12], "proposal_id": proposal, "comparison_run_id": comparison,
            "parent_manifest_sha256": parent,
        }
        manifest_path = root / "profile-manifest.json"
        write_json(manifest_path, manifest)
        run = dict(
            manifest, run_id=build[32:], manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            environment={"device": device, "runtime": {"triton": "test"}}, effective_configs=[],
        )
        write_json(root / "output/profile-run.json", run)
        (root / "output/summary.csv").write_text("kernel,duration\nstage1,100 us\n", encoding="utf-8")
        (root / "output/trace.perf").write_bytes(b"unused")
        return root

    def baseline_and_proposal(self):
        root = self.workspace("baseline")
        baseline = journal.ingest(self.log, root, report())
        suggestion = journal.append(self.log, {
            "type": "suggestion", "operator": baseline["operator"], "build_sha256": baseline["build_sha256"],
            "text": "Reduce the number of waves per workgroup.", "comparison_run_id": baseline["run_id"],
        })
        return root, baseline, suggestion

    def test_linked_candidate_compares_and_reuses_return(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        root = self.workspace("candidate", proposal=suggestion["id"], comparison=baseline["run_id"], parent=baseline["manifest_sha256"])
        (root / "output/summary.csv").write_text("kernel,duration\nstage1,0.050 ms\n", encoding="utf-8")
        candidate = journal.ingest(self.log, root, report(0.050, "ms"))
        self.assertEqual(candidate["proposal_id"], suggestion["id"])
        self.assertEqual(candidate["comparison"]["metrics"][0]["speedup"], 2)
        self.assertEqual(candidate["comparison"]["metrics"][0]["decrease_pct"], 50)
        (root / "output/trace.perf").write_bytes(b"irrelevant change")
        self.assertEqual(journal.ingest(self.log, root, report(0.050, "ms")), candidate)
        _, events = journal._read_journal(self.log)
        self.assertEqual(len(events), 3)
        self.assertEqual(candidate["missing_csv"], ["details.csv", "thread_trace.csv"])

    def test_failed_correctness_and_incompatible_returns_are_retained(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        for index, (options, measurements, reason) in enumerate((
            ({}, report(correctness="failed"), "correctness_not_passed"),
            ({"device": "different"}, report(), "device_or_runtime_mismatch"),
            ({"pt": "other"}, report(), "operator_entry_or_pt_mismatch"),
            ({"parent": digest("different-parent")}, report(), "comparison_manifest_mismatch"),
            ({}, report(launch="stage1/other"), "no_matching_time_metrics"),
            ({}, report(unit="unknown"), "no_matching_time_metrics"),
        )):
            with self.subTest(reason=reason):
                root = self.workspace(f"candidate{index}", proposal=suggestion["id"], comparison=baseline["run_id"], **options)
                event = journal.ingest(self.log, root, measurements)
                self.assertEqual(event["comparison"], {"status": "incompatible", "reason": reason, "metrics": []})

    def test_modified_returns_cannot_reuse_a_run_id(self):
        root, _, _ = self.baseline_and_proposal()
        (root / "output/summary.csv").write_text("kernel,duration\nstage1,1 us\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different return"):
            journal.ingest(self.log, root, report(1))
        run_path = root / "output/profile-run.json"
        run = json.loads(run_path.read_text())
        run["pt_sha256"] = digest("wrong")
        write_json(run_path, run)
        with self.assertRaisesRegex(ValueError, "pt_sha256"):
            journal.ingest(self.log, root, report())

    def test_short_build_collision_rejected_for_authored_events(self):
        _, baseline, _ = self.baseline_and_proposal()
        collided = baseline["build_id"] + "0" * 52
        with self.assertRaisesRegex(ValueError, "Short build ID collision"):
            journal.append(self.log, {
                "type": "analysis", "operator": baseline["operator"], "build_sha256": collided, "text": "New analysis",
            })

    def test_csv_evidence_must_match_actual_export_and_units(self):
        root = self.workspace("xcompute")
        (root / "output/summary.csv").write_text("kernel;duration;units\nstage1;100;µs\n", encoding="utf-16")
        measurements = report()
        evidence = measurements["metrics"][0]["evidence"]
        evidence.update(delimiter=";", unit_field="units")
        with self.assertRaisesRegex(ValueError, "differs from the cited CSV cell"):
            wrong_value = dict(measurements["metrics"][0], value=101)
            journal.ingest(self.log, root, dict(measurements, metrics=[wrong_value]))
        with self.assertRaisesRegex(ValueError, "time unit"):
            wrong_unit = dict(measurements["metrics"][0], unit="ns")
            journal.ingest(self.log, root, dict(measurements, metrics=[wrong_unit]))
        event = journal.ingest(self.log, root, measurements)
        self.assertEqual(event["metrics"][0]["evidence"]["csv_value"], "100")

    def test_benchmark_protocol_is_separate_and_evidence_is_archived(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        root = self.workspace("benchmark-only", proposal=suggestion["id"], comparison=baseline["run_id"])
        (root / "output/independent.csv").write_text("kernel,duration\nstage1,100 us\n", encoding="utf-8")
        (root / "output/check.log").write_text("reference passed", encoding="utf-8")
        measurements = report()
        measurements["metrics"][0].update(source="benchmark", evidence={"path": "output/independent.csv"})
        measurements["correctness"].update(path="output/check.log")
        event = journal.ingest(self.log, root, measurements)
        self.assertEqual(event["comparison"]["reason"], "no_matching_time_metrics")
        self.assertIn("output/check.log", event["artifacts"])


if __name__ == "__main__":
    unittest.main()
