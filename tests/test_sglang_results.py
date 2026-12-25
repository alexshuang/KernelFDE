"""Offline checks for per-group CSVs and publication from independent launchers."""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
sys.path.insert(0, str(ASSETS))
from module_profile import PROFILE_FIELDS, TRITON_FIELDS
from module_results import TRITON_SUMMARY, publish, write_group, write_triton_summary


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plan(run_id, book="shape_01"):
    return dict(run_id=run_id, timestamp="2026-01-01T00:00:00+00:00", tag="优化,一",
                workbook=book + ".xlsx", sheet="decode_shape", seed=17, repeat=5)


def case(phase="draft_decode", public=7):
    return dict(id="r66_" + phase, module="eagle3_mha", phase=phase, backend="triton",
                native={"class_name": "LlamaAttention"}, row=66, rank=0, group="g3",
                public_group=public, batch=4, kv_len=131072)


def result(c, index, *traces):
    return dict(id=c["id"], runtime_group=index, public_group=c["public_group"],
                profile="VERIFIED" if traces else "OFF", traces=traces,
                runtime=dict(backend=c["backend"], device="cuda:0", page_size=64),
                status="EXECUTED", latency_ms=dict(samples=5, mean=10.5, median=10.4))


def trace(folder, step, *events, state="VERIFIED", reason=""):
    directory = folder / f"trace_{step}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "profile.csv"
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=PROFILE_FIELDS)
        writer.writeheader()
        # A grouped profiler row must never count towards target latency.
        writer.writerow(dict(row_kind="profiler", name="long, name\nwith details",
                             calls=100, device_total_us=5000, input_shapes="[[4,3],[2]]"))
        for event, name, duration in events:
            writer.writerow(dict(row_kind="target_kernel", event_id=event, kernel=name,
                                 host_function="fused", implementation="triton", device=0,
                                 duration_us=duration, stream=event % 2))
    return dict(round=step, substep=0, trace=str(directory / "trace.json.gz"),
                target_implementations=["triton"] if events else [],
                profile_csv=str(path), target_status=state, target_reason=reason)


def triton_trace(folder, step, *events, status="VERIFIED"):
    directory = folder / f"forward_{step}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "triton_kernels.csv"
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=TRITON_FIELDS)
        writer.writeheader()
        for index, event in enumerate(events):
            row = dict(case_id=case()["id"], row=66, module="attention", phase="decode",
                       backend="dsv4", round=step, substep=0, batch=2, q_len=1, kv_len=512,
                       history_len=65536, actual_q_lens="[1, 1]", actual_kv_lens="[65537, 65537]",
                       event_id=index, host_function="fused", logical_kernel="_fused",
                       kernel="_fused_12", device=0, stream=0, duration_us=3, implementation="triton")
            writer.writerow({**row, **event})
    return dict(trace=str(directory / "trace.json.gz"), triton_csv=str(path), target_status=status)


def publish_one(base, run, book="shape_01", index=0):
    folder = base / run
    p, c = plan(run, book), case()
    r = result(c, index, trace(folder, 0, (1, "splitk", 3)))
    write_group(folder, p, index, [c], [r])
    return publish(folder, p, [r], base / "results")


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "results"
        self.book = self.root / "shape_01"

    def test_dsa_dispatch_and_previous_csv_header(self):
        from module_profile import DSA_FIELDS
        from module_results import BENCHMARK

        self.root.mkdir()
        old = self.root / "benchmark_summary.csv"
        with old.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=BENCHMARK[:-len(DSA_FIELDS)])
            writer.writeheader()
            writer.writerow(dict(run_id="previous", row=33, tag="pre-DSA"))
        p, c, folder = plan("run"), case(), self.base / "run"
        c.update(backend="dsa", dsa_decode_backend="triton")
        r = result(c, 0, trace(folder, 0, (1, "splitk", 3)))
        r["runtime"].update(dsa_prefill_backend="triton", dsa_decode_backend="triton",
                            observed=dict(dsa_stage="decode", dsa_impl="triton", dsa_entry="splitk",
                                          forward_mode="DECODE"))
        write_group(folder, p, 0, [c], [r])
        publish(folder, p, [r], self.root)
        previous, new = rows(old)
        self.assertEqual(previous["tag"], "pre-DSA")
        self.assertEqual(previous["dsa_impl"], "")
        for item in (new, rows(folder / "kernel_summary.csv")[0],
                     rows(folder / "group_000/profile.csv")[0]):
            self.assertEqual(item["requested_dsa_prefill_backend"], "")
            self.assertEqual(item["requested_dsa_decode_backend"], "triton")
            self.assertEqual(item["dsa_prefill_backend"], "triton")
            self.assertEqual(item["dsa_entry"], "splitk")
            self.assertEqual(item["forward_mode"], "DECODE")

    def test_triton_aggregates_unique_events_across_steps_and_streams(self):
        run = self.base / "profiles/run"
        first = triton_trace(run, 0, {}, {"event_id": 0}, {"stream": 1, "duration_us": 9},
                             {"implementation": "flashmla"})
        second = triton_trace(run, 1, {"duration_us": 6}, status="PARTIAL")
        unknown = triton_trace(run, 2, {}, status="UNVERIFIED")
        missing = triton_trace(run, 3, {})
        del missing["target_status"]
        batch = [result(case(), 0, first, first, second, unknown, missing)]
        path = run / "triton_summary.csv"
        for _ in range(2):
            self.assertEqual(write_triton_summary(run, batch), str(path.resolve()))
            summary, = rows(path)
            self.assertEqual(summary["backend"], "dsv4")
            self.assertEqual(summary["calls"], "3")
            self.assertEqual(float(summary["total_us"]), 18)
            self.assertEqual(float(summary["mean_us"]), 6)

    def test_triton_preserves_shape_host_kernel_device_and_case(self):
        run = self.base / "profiles/run"
        first = triton_trace(run, 0, {})
        variants = [dict(q_len=2), dict(kv_len=256), dict(actual_q_lens="[2, 1]"),
                    dict(actual_kv_lens="[65536, 65538]"), dict(host_function="other"),
                    dict(logical_kernel="_other"), dict(kernel="_fused_13"), dict(device=1)]
        others = [triton_trace(run, n, variant) for n, variant in enumerate(variants, 1)]
        c = case("draft_extend")
        another = triton_trace(run, 10, dict(case_id=c["id"]))
        batch = [result(case(), 0, first, *others), result(c, 0, another)]
        data = rows(Path(write_triton_summary(run, batch)))
        self.assertEqual(len(data), len(variants) + 2)
        self.assertTrue(all(row["calls"] == "1" for row in data))

    def test_triton_only_uses_listed_details_and_handles_empty_profile(self):
        run = self.base / "profiles/run"
        triton_trace(run, 0, {})
        legacy = trace(run, 1, (1, "splitk", 3))
        self.assertIsNone(write_triton_summary(run, [result(case(), 0)]))
        self.assertIsNone(write_triton_summary(run, [result(case(), 0, legacy)]))
        path = run / "triton_summary.csv"
        self.assertFalse(path.exists())
        empty = triton_trace(run, 2, status="UNVERIFIED")
        write_triton_summary(run, [result(case(), 0, empty)])
        self.assertEqual(path.read_text().splitlines(), [",".join(TRITON_SUMMARY)])

    def test_triton_rejects_wrong_run_case_or_invalid_event(self):
        run = self.base / "profiles/run"
        missing = dict(triton_csv=str(run / "missing.csv"))
        with self.assertRaises(FileNotFoundError):
            write_triton_summary(run, [result(case(), 0, missing)])
        for t in (triton_trace(self.base / "previous", 0, {}),
                  triton_trace(run, 0, dict(case_id="unrelated")),
                  triton_trace(run, 1, dict(duration_us="nan")),
                  triton_trace(run, 2, dict(event_id=""))):
            with self.assertRaises(ValueError):
                write_triton_summary(run, [result(case(), 0, t)])
        self.assertFalse((run / "triton_summary.csv").exists())

    def test_multi_case_group_and_verified_events(self):
        p, group = plan("first"), self.base / "first"
        x, y = case(), case("draft_extend")
        t1 = trace(group, 0, (0, "splitk", 1), (1, "splitk", 2), (2, "combine", 4))
        t2 = trace(group, 1, (0, "splitk", 9), state="PARTIAL", reason="unresolved launch")
        t3 = trace(group, 2, state="UNVERIFIED", reason="no correlation")
        batch = [result(x, 0, t1, t2), result(y, 0, t3)]
        paths = write_group(group, p, 0, [x, y], batch)
        reports = publish(group, p, batch, self.root)
        bench = rows(Path(paths["benchmark"]))
        self.assertEqual([r["phase"] for r in bench], ["draft_decode", "draft_extend"])
        self.assertEqual(bench[0]["tag"], p["tag"])
        self.assertEqual(bench[0]["observed_backend"], "triton")
        self.assertEqual(bench[0]["target_implementations"], "triton")
        self.assertEqual(bench[0]["median_ms"], "10.4")
        self.assertEqual(bench[0]["target_status"], "PARTIAL")
        self.assertEqual(bench[1]["target_reason"], "no correlation")
        self.assertEqual(rows(Path(paths["profile"]))[0]["name"], "long, name\nwith details")
        for level in ("run", "workbook", "global"):
            self.assertEqual(rows(Path(reports[level]["benchmark_summary"])), bench)
            kernels = rows(Path(reports[level]["kernel_summary"]))
            self.assertEqual([k["kernel"] for k in kernels], ["splitk", "combine"])
            self.assertEqual([k["calls"] for k in kernels], ["3", "1"])
            self.assertEqual([k["total_us"] for k in kernels], ["12.0", "4.0"])
            self.assertEqual([k["mean_us"] for k in kernels], ["4.0", "4.0"])
            self.assertEqual([k["active_forwards"] for k in kernels], ["2", "1"])
            self.assertEqual([k["profile_forwards"] for k in kernels], ["2", "2"])

    def test_verify_triton_cross_checks_detail_and_totals_against_profile(self):
        with patch.object(sys, "path", [str(ASSETS.parent / "scripts"), *sys.path]):
            from verify_module import _verify_triton

        directory = self.base / "profiles/run"
        t = triton_trace(directory, 0, {}, {"duration_us": 9})
        cases = [result(case(), 0, t)]
        summary = write_triton_summary(directory, cases)
        report = dict(cases=cases, traces=str(directory), triton_summary=summary)
        detail = Path(t["triton_csv"])
        events = {(t["trace"], row["event_id"]): row for row in rows(detail)}
        _verify_triton(report, events.copy())
        with self.assertRaisesRegex(ValueError, "unexpected Triton event"):
            _verify_triton(report, {})
        path = Path(summary)
        path.write_text(path.read_text(encoding="utf8").replace("12.0", "99.0"), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Triton summary mismatch"):
            _verify_triton(report, events.copy())
        (detail.parent / "kernel_summary.csv").touch()
        with self.assertRaisesRegex(ValueError, "unexpected trace layout"):
            _verify_triton(report, events.copy())

    def test_multiple_workbooks_retry_and_filtered_groups(self):
        publish_one(self.base, "r1", index=5)
        publish_one(self.base, "r2", book="shape_02")
        publish_one(self.base, "r3", index=0)
        publish_one(self.base, "r1", index=5)
        for name in ("benchmark_summary.csv", "kernel_summary.csv"):
            self.assertEqual([x["run_id"] for x in rows(self.root / name)], ["r1", "r2", "r3"])
            self.assertEqual([x["run_id"] for x in rows(self.book / name)], ["r1", "r3"])
            self.assertEqual(len(rows(self.root / "shape_02" / name)), 1)
        records = rows(self.book / "group_007" / "benchmark.csv")
        self.assertEqual([x["runtime_group"] for x in records], ["5", "0"])
        self.assertEqual([x["source_group"] for x in records], ["g3", "g3"])
        self.assertEqual(len(rows(self.book / "group_007" / "profile.csv")), 4)
        self.assertFalse((self.book / "group_000").exists())

    def test_no_profile_and_unsupported_runtime_groups_share_public_group(self):
        folder, p = self.base / "split", plan("split")
        x, y = case(), case("draft_extend")
        # Unsupported cases are isolated at runtime, even if their source group is the same.
        a = result(x, 0)
        b = dict(id=y["id"], status="UNSUPPORTED", runtime_group=1, reason="requires dsv4")
        write_group(folder, p, 0, [x], [a])
        write_group(folder, p, 1, [y], [b])
        output = publish(folder, p, [a, b], self.root)
        self.assertEqual(rows(folder / "group_000/profile.csv"), [])
        self.assertEqual(rows(self.book / "group_007/profile.csv"), [])
        first, second = rows(self.book / "group_007/benchmark.csv")
        self.assertEqual(first["target_status"], "OFF")
        self.assertEqual(second["reason"], "requires dsv4")
        for key in ("samples", "mean_ms", "median_ms", "observed_backend"):
            self.assertEqual(second[key], "")
        for level in output.values():
            self.assertIsNone(level["kernel_summary"])
        self.assertFalse(any(self.base.rglob("kernel_summary.csv")))

    def test_failed_or_unverified_profile_preserves_history(self):
        publish_one(self.base, "before")
        old = (self.root / "kernel_summary.csv").read_bytes()
        folder, p, c = self.base / "after", plan("after"), case()
        r = result(c, 0, trace(folder, 0, state="UNVERIFIED", reason="missing ID"))
        r.update(status="FAILED", profile="FAILED", profile_error="missing trace")
        write_group(folder, p, 0, [c], [r])
        output = publish(folder, p, [r], self.root)
        self.assertIsNone(output["global"]["kernel_summary"])
        self.assertEqual((self.root / "kernel_summary.csv").read_bytes(), old)
        last = rows(self.root / "benchmark_summary.csv")[-1]
        self.assertEqual(last["status"], "FAILED")
        self.assertIn("missing trace", last["target_reason"])
        self.assertEqual(last["samples"], "5")

    def test_failed_publication_retry_does_not_duplicate_committed_files(self):
        self.root.mkdir()
        path = self.root / "benchmark_summary.csv"
        path.write_text("wrong,header\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unexpected CSV columns"):
            publish_one(self.base, "retry")
        self.assertEqual(path.read_text(encoding="utf-8"), "wrong,header\n")
        self.assertTrue((self.base / "retry/kernel_summary.csv").is_file())
        path.unlink()
        publish_one(self.base, "retry")
        self.assertEqual(len(rows(path)), 1)
        self.assertEqual(len(rows(self.book / "benchmark_summary.csv")), 1)
        self.assertEqual(len(rows(self.book / "group_007/profile.csv")), 2)

    def test_independent_launchers_share_one_root(self):
        command = ("import sys;from pathlib import Path;"
                   "from test_sglang_results import publish_one;"
                   "publish_one(Path(sys.argv[1]),sys.argv[2])")
        children = [subprocess.Popen([sys.executable, "-B", "-c", command, str(self.base), str(i)],
                                     cwd=Path(__file__).parent, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT) for i in range(4)]
        for child in children:
            stdout, _ = child.communicate(timeout=45)
            self.assertEqual(child.returncode, 0, stdout)
        for path in [self.root / "benchmark_summary.csv", self.book / "kernel_summary.csv",
                     self.book / "group_007/benchmark.csv"]:
            self.assertEqual(sorted(r["run_id"] for r in rows(path)), ["0", "1", "2", "3"])
        self.assertEqual(len(rows(self.book / "group_007/profile.csv")), 8)


if __name__ == "__main__":
    unittest.main()
