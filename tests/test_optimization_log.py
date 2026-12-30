import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import quote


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
        self.sidecar = self.root / "优化日志.events.json"
        patcher = patch.object(journal, "load_verified", lambda root: json.loads((root / "profile-manifest.json").read_text()))
        patcher.start()
        self.addCleanup(patcher.stop)

    def workspace(self, name, *, proposal=None, comparison=None, device="gfx938", pt="input", parent=None, shape=None,
                  git_commit=None, parent_git_commit=None):
        root = self.root / name
        (root / "output").mkdir(parents=True)
        build = digest(name)
        manifest = {
            "schema_version": 1, "operator": "decode_attention", "entry": "decode_attention_fwd",
            "code_sha256": digest(f"code:{name}"), "pt_sha256": digest(pt),
            "build_sha256": build, "build_id": build[:12], "proposal_id": proposal, "comparison_run_id": comparison,
            "parent_manifest_sha256": parent,
        }
        if shape is not None:
            shape_digest = digest(shape)
            case_digest = hashlib.sha256(bytes.fromhex(manifest["code_sha256"]) + bytes.fromhex(shape_digest))
            manifest.update(input_shape_sha256=shape_digest, case_sha256=case_digest.hexdigest())
        if git_commit is not None:
            manifest["git_commit"] = git_commit
        if parent_git_commit is not None:
            manifest["parent_git_commit"] = parent_git_commit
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

    def test_legacy_exports_keep_original_paths_and_cannot_mix_with_new_exports(self):
        case = self.workspace("legacy")
        metadata = case / "output/profile-run.json"
        run = json.loads(metadata.read_bytes())
        for folder in ("config", "configs"):
            path = f"output/{folder}/work-device=gfx938_cu72.json"
            (case / path).parent.mkdir()
            (case / path).write_bytes(b"{}")
            run["effective_configs"].append({"path": path, "sha256": digest("{}")})
            write_json(metadata, run)
            if folder == "config":
                self.assertEqual(journal._read_return(case)[1][path], digest("{}"))
            else:
                with self.assertRaisesRegex(ValueError, "Conflicting configuration directories"):
                    journal._read_return(case)

    def manual_promotion(self):
        baseline, source, first, latest = (digest(name)[:40] for name in ("baseline", "copied", "first", "latest"))
        manifest = {"operator": "decode_attention", "build_sha256": digest("manual")}
        promotion = {
            "baseline_commit": baseline, "git_commit": latest, "proposal_commit": latest,
            "return": "round-return.zip", "summary_csv": "candidates/optimize_summary_test.csv",
            "decision": {
                "eligible": True, "run_id": digest("manual run")[:32],
                "comparison_run_id": digest("baseline run")[:32],
                "benchmark": [{"benchmark": "decode", "occurrence": 1, "baseline": "100", "baseline_unit": "us",
                               "candidate": "90", "candidate_unit": "us", "latency_change_percent": "-10"}],
            },
            "manual": {
                "name": "manual", "source_commit": source, "mode": "native",
                "commits": [{"sha": first, "message": "## 123456789abc/0001 优化\n\n用户补充说明。"},
                            {"sha": latest, "message": "speed up [load](other)\n\n复测说明。"}],
                "files_manual": ["kernel.py"], "files_inherited": ["launcher.py"],
                "files_total": ["kernel.py", "launcher.py"],
            },
        }
        return manifest, promotion

    def test_manual_promotion_keeps_ordered_provenance_and_measured_head(self):
        manifest, promotion = self.manual_promotion()
        promotion["decision"]["native_config_hits"] = {
            "baseline": [{"kernel": "stage1", "key": "(1,)", "options": {"BLOCK_N": 64, "num_warps": 4}}],
            "candidate": [{"kernel": "stage1", "key": "(1,)", "options": {"BLOCK_N": 64, "num_warps": 8}}],
        }
        event = journal.record_promotion(self.log, manifest, promotion)
        self.assertEqual(journal.record_promotion(self.log, manifest, promotion), event)
        self.assertEqual(json.loads(self.sidecar.read_bytes())["events"], [event])
        self.assertEqual(event["promotion"]["manual"], promotion["manual"])
        markdown = self.log.read_text(encoding="utf-8")
        self.assertIn("相对复制源的净改动涉及 kernel.py", markdown)
        self.assertIn("保留的继承改动涉及 launcher.py", markdown)
        self.assertIn(promotion["manual"]["source_commit"], markdown)
        self.assertIn(r"\#\# 123456789abc/0001 优化", markdown)
        self.assertIn(r"speed up \[load\]\(other\)", markdown)
        self.assertIn("100 us → 90 us", markdown)
        self.assertIn(r"num\_warps 4 → 8", markdown)
        self.assertNotIn("64 → 64", markdown)
        self.assertIn(promotion["decision"]["run_id"], markdown)
        self.assertEqual(markdown.count("100 us → 90 us"), 1)

    def test_reviewed_manual_summary_and_reverted_changes(self):
        manifest, promotion = self.manual_promotion()
        promotion["manual"]["files_manual"] = []
        promotion["manual"]["files_total"] = promotion["manual"]["files_inherited"]
        event = journal.record_promotion(self.log, manifest, promotion)
        self.assertIn("文件内容与复制源一致", event["text"])
        self.assertNotIn("kernel.py", event["text"])
        alternate_log = self.root / "reviewed.md"
        detail = "保留复制源的启动顺序。手动试验最终恢复原实现。"
        reviewed = journal.record_promotion(alternate_log, manifest, promotion, detail)
        self.assertEqual(reviewed["text"], detail)
        self.assertEqual(reviewed["promotion"]["manual"], promotion["manual"])

    def test_manual_replay_promotion_records_original_history_and_new_measurement(self):
        manifest, promotion = self.manual_promotion()
        original_commit = promotion["git_commit"]
        replay_commit = digest("replayed commit")[:40]
        origin = dict(promotion.pop("manual"), original_git_commit=original_commit)
        promotion.update(manual_origin=origin, git_commit=replay_commit, proposal_commit=replay_commit)

        event = journal.record_promotion(self.log, manifest, promotion)
        self.assertEqual(event["promotion"]["manual_origin"], origin)
        markdown = self.log.read_text(encoding="utf-8")
        self.assertIn(f"本轮重放实测提交 `{replay_commit}`", markdown)
        self.assertIn(f"重放源为手动提交 `{original_commit}`", markdown)
        self.assertIn("相对原轮次基线的净改动", markdown)
        self.assertEqual(markdown.count("100 us → 90 us"), 1)
        origin["original_git_commit"] = replay_commit
        with self.assertRaisesRegex(ValueError, "must match the recorded HEAD"):
            journal.record_promotion(self.log, manifest, promotion)

    def test_ingests_manual_return_against_its_same_round_baseline(self):
        _, promotion = self.manual_promotion()
        baseline = self.workspace("baseline", git_commit=promotion["baseline_commit"])
        before = journal.ingest(self.log, baseline, report())
        candidate = self.workspace("manual", proposal="recorded-manual-commit", comparison="same-round",
                                   git_commit=promotion["git_commit"], parent=before["manifest_sha256"],
                                   parent_git_commit=promotion["baseline_commit"])
        manifest_path = candidate / "profile-manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        write_json(manifest_path, dict(manifest, manual=promotion["manual"]))
        run_path = candidate / "output/profile-run.json"
        run = json.loads(run_path.read_bytes())
        write_json(run_path, dict(run, comparison_run_id=before["run_id"],
                                  manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()))
        (candidate / "output/summary.csv").write_text("kernel,duration\nstage1,90 us\n", encoding="utf-8")

        result = journal.ingest(self.log, candidate, report(90))
        self.assertEqual(result["manual"], promotion["manual"])
        self.assertEqual(result["comparison"]["status"], "compared")
        self.assertEqual(result["comparison"]["metrics"][0]["after"]["value"], 90)

    def replay_round(self):
        round_id = "d68003c5d066-20261210113000"
        name = "lazy-softmax"
        alias = f"{round_id}-reuse-{name}"
        baseline_commit, candidate_commit, carried_commit = (digest(item)[:40] for item in ("base", "new", "old"))
        root = self.root / round_id
        baseline_root = self.workspace(f"{round_id}/baseline", git_commit=baseline_commit)
        baseline = journal.ingest(self.log, baseline_root, report())
        candidate = self.workspace(f"{round_id}/candidates/{name}", proposal=alias, comparison="same-round",
                                   parent=baseline["manifest_sha256"], git_commit=candidate_commit,
                                   parent_git_commit=baseline_commit)
        run_path = candidate / "output/profile-run.json"
        run = json.loads(run_path.read_bytes())
        write_json(run_path, dict(run, comparison_run_id=baseline["run_id"]))
        write_json(root / "round.json", {
            "schema_version": 1, "phase": "round", "round_id": round_id, "candidates": [name],
            "case_commits": {"baseline": baseline_commit, name: candidate_commit},
            "carried_from": {name: carried_commit},
        })
        return root, baseline, candidate, alias, carried_commit

    def test_replay_suggestion_alias_is_persisted_and_compares_with_new_baseline(self):
        _, _, previous = self.baseline_and_proposal()
        root, baseline, candidate, alias, carried_commit = self.replay_round()
        with self.assertRaisesRegex(ValueError, "Unknown suggestion event"):
            journal.ingest(self.log, candidate, report())
        suggestion, = journal.record_replay_suggestions(self.log, root)
        self.assertEqual(suggestion["proposal_id"], suggestion["id"])
        self.assertEqual(suggestion["build_sha256"], baseline["build_sha256"])
        self.assertEqual(suggestion["replay"]["alias"], alias)
        self.assertEqual(suggestion["replay"]["carried_from"], carried_commit)
        self.assertEqual(suggestion["replay"]["baseline_manifest_sha256"], baseline["manifest_sha256"])
        sidecar = self.sidecar.read_bytes()
        self.assertEqual(journal.record_replay_suggestions(self.log, root), [suggestion])
        self.assertEqual(self.sidecar.read_bytes(), sidecar)
        self.assertEqual(journal._read_journal(self.log)[0][1], previous)
        self.assertNotIn(suggestion["id"], self.log.read_text(encoding="utf-8"))

        (candidate / "output/summary.csv").write_text("kernel,duration\nstage1,50 us\n", encoding="utf-8")
        result = journal.ingest(self.log, candidate, report(50))
        self.assertEqual(result["proposal_id"], alias)
        self.assertEqual(result["comparison"]["event_id"], baseline["id"])
        self.assertEqual(result["comparison"]["metrics"][0]["speedup"], 2)

    def test_replay_suggestion_rejects_conflicting_origin_and_wrong_candidate_parent(self):
        root, _, candidate, _, _ = self.replay_round()
        journal.record_replay_suggestions(self.log, root)
        sidecar = self.sidecar.read_bytes()
        descriptor_path = root / "round.json"
        descriptor = json.loads(descriptor_path.read_bytes())
        descriptor["carried_from"]["lazy-softmax"] = digest("other commit")[:40]
        write_json(descriptor_path, descriptor)
        with self.assertRaisesRegex(ValueError, "Conflicting replay suggestion alias"):
            journal.record_replay_suggestions(self.log, root)

        manifest_path = candidate / "profile-manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["parent_manifest_sha256"] = digest("different baseline")
        write_json(manifest_path, manifest)
        run_path = candidate / "output/profile-run.json"
        run = json.loads(run_path.read_bytes())
        write_json(run_path, dict(run, manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()))
        with self.assertRaisesRegex(ValueError, "does not match the round manifest"):
            journal.record_replay_suggestions(self.log, root)
        with self.assertRaisesRegex(ValueError, "does not match its registered replay suggestion"):
            journal.ingest(self.log, candidate, report())
        self.assertEqual(self.sidecar.read_bytes(), sidecar)

    def test_linked_candidate_compares_and_reuses_return(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        root = self.workspace("candidate", proposal=suggestion["id"], comparison=baseline["run_id"], parent=baseline["manifest_sha256"])
        (root / "output/summary.csv").write_text("kernel,duration\nstage1,0.050 ms\n", encoding="utf-8")
        candidate = journal.ingest(self.log, root, report(0.050, "ms"))
        self.assertEqual(candidate["proposal_id"], suggestion["id"])
        self.assertEqual(candidate["comparison"]["event_id"], baseline["id"])
        self.assertEqual(candidate["comparison"]["metrics"][0]["speedup"], 2)
        self.assertEqual(candidate["comparison"]["metrics"][0]["decrease_pct"], 50)
        (root / "output/trace.perf").write_bytes(b"irrelevant change")
        (root / "output/dispatch_summary.csv").write_text("Kernel,Duration [ms]\nstage1,1\n", encoding="utf-8")
        self.assertEqual(journal.ingest(self.log, root, report(0.050, "ms")), candidate)
        events, _ = journal._read_journal(self.log)
        self.assertEqual(len(events), 3)
        self.assertEqual(candidate["missing_csv"], ["details.csv", "thread_trace.csv"])
        section = self.log.read_text(encoding="utf-8").split(f"## {candidate['id']} 分析")[1]
        self.assertTrue(section.startswith("\n\n- kernel stage1 duration 50 us"))
        self.assertIn(f"speed-up（相比 {baseline['id']}）", section)
        self.assertIn("2× (100 → 50 us, -50%)", section)

    def test_same_round_uses_a_newly_measured_baseline_for_a_historical_analysis(self):
        baseline = journal.ingest(self.log, self.workspace("baseline"), report())
        suggestion = journal.append(self.log, {
            "type": "suggestion", "operator": baseline["operator"], "build_sha256": baseline["build_sha256"],
            "text": "Change the layout.",
        })
        root = self.workspace("fresh-candidate", proposal=suggestion["id"], comparison="same-round",
                              parent=baseline["manifest_sha256"])
        (root / "output/summary.csv").write_text("kernel,duration\nstage1,50 us\n", encoding="utf-8")
        path = root / "output/profile-run.json"
        run = json.loads(path.read_bytes())
        write_json(path, dict(run, comparison_run_id=run["run_id"]))
        with self.assertRaisesRegex(ValueError, "Invalid same-round baseline run ID"):
            journal.ingest(self.log, root, report(50))
        write_json(path, dict(run, comparison_run_id=baseline["run_id"]))
        comparison = journal.ingest(self.log, root, report(50))["comparison"]
        self.assertEqual(comparison["event_id"], baseline["id"])
        self.assertEqual(comparison["metrics"][0]["speedup"], 2)

    def test_analysis_starts_with_all_dispatch_durations_in_microseconds(self):
        root = self.workspace("xcompute-all")
        (root / "output/summary.csv").write_text(
            'Dispatch ID,Function Name,Grid Size,Duration [ms]\n'
            '25,stage1,"512, 8, 1",1.4979\n'
            '26,stage2,"512, 32, 1",0.0669\n'
            '27,stage1,"512, 8, 1",0.4000\n',
            encoding="utf-8",
        )
        analysis = journal.ingest(self.log, root, dict(report(), metrics=[], text="Stage 1 访存待验证。"))
        self.assertEqual([row["dispatch"] for row in analysis["kernel_durations"]], ["25", "26", "27"])
        section = self.log.read_text(encoding="utf-8").split(f"## {analysis['id']} 分析")[1]
        self.assertTrue(section.startswith(
            "\n\n- kernel stage1（dispatch 25） duration 1497.9 us\n"
            "- kernel stage2（dispatch 26） duration 66.9 us\n"
            "- kernel stage1（dispatch 27） duration 400 us\n\n"
            "性能瓶颈分析：Stage 1 访存待验证。"
        ))
        self.assertNotIn("speed-up", section)

    def test_migration_preserves_legacy_ids_prose_and_future_appends(self):
        root, baseline, suggestion = self.baseline_and_proposal()
        original = (
            f"# 优化日志\n\n## {baseline['id']}\n\n旧日志里的人工复核。\n\n"
            f"```json\n{json.dumps(baseline)}\n```\n\n"
            f"<!-- kernelfde-event {suggestion['id']}\n{json.dumps(suggestion)}\n-->\n"
        )
        self.log.write_text(original, encoding="utf-8")
        self.sidecar.unlink()
        self.assertEqual(journal._read_journal(self.log)[0], [baseline, suggestion])
        self.assertFalse(self.sidecar.exists())
        self.assertEqual(journal.migrate(self.log), [baseline, suggestion])
        migrated = self.log.read_text(encoding="utf-8")
        self.assertIn(f"[结构化记录]({quote(self.sidecar.name)})", migrated)
        self.assertIn(f"## {baseline['id']} 分析\n\n旧日志里的人工复核。", migrated)
        self.assertNotIn("```json", migrated)
        self.assertNotIn("<!--", migrated)
        self.assertEqual(json.loads(self.sidecar.read_text(encoding="utf-8"))["events"], [baseline, suggestion])
        summary = root / "output/summary.csv"
        analysis = journal.append(self.log, {
            "operator": baseline["operator"], "build_sha256": baseline["build_sha256"],
            "type": "analysis", "text": "补充历史证据。",
        }, summary)
        self.assertEqual(analysis["kernel_durations"][0]["duration_us"], 100)
        self.assertEqual(analysis["summary_sha256"], hashlib.sha256(summary.read_bytes()).hexdigest())
        change = journal.append(self.log, {
            "operator": baseline["operator"], "build_sha256": digest("optimized"),
            "type": "change", "text": "调整每个工作组的 wave 数。",
            "proposal_id": suggestion["id"], "parent": analysis["id"], "output": "candidates/adjust-waves",
        })
        entries, _ = journal._read_journal(self.log)
        text = self.log.read_text(encoding="utf-8")
        self.assertEqual([entry["type"] for entry in entries], ["return", "suggestion", "analysis", "change"])
        self.assertTrue(text.startswith(migrated))
        self.assertIn(
            f"## {change['id']} 优化\n\nparent：{analysis['id']}\n\n"
            "优化详情：调整每个工作组的 wave 数。\n\n输出：candidates/adjust-waves",
            text,
        )

    def test_migrate_updates_legacy_labels_and_edited_candidate_output(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        change = journal.append(self.log, {
            "type": "change", "operator": baseline["operator"], "build_sha256": digest("optimized"),
            "proposal_id": suggestion["id"], "text": "验证 wave 布局。", "output": "candidates/adjust-waves",
        })
        change["output"] = "old-round.zip"
        original = (
            f"# 优化日志\n\n## {baseline['id']} 性能分析\n\n旧耗时复核。\n\n"
            f"```json\n{json.dumps(baseline)}\n```\n\n"
            f"<!-- kernelfde-event {suggestion['id']}\n{json.dumps(suggestion)}\n-->\n\n"
            f"## {change['id']} 性能优化\n\n人工复核 wave 布局。\n\n输出：old-round.zip\n\n"
            f"```json\n{json.dumps(change)}\n```\n"
        )
        self.log.write_text(original, encoding="utf-8")
        self.sidecar.unlink()
        self.assertEqual(journal.migrate(self.log), [baseline, suggestion, change])
        migrated = self.log.read_text(encoding="utf-8")
        self.assertIn(f"## {baseline['id']} 分析\n\n旧耗时复核。", migrated)
        self.assertIn(f"## {change['id']} 优化\n\n人工复核 wave 布局。\n\n输出：old-round.zip", migrated)

        data = json.loads(self.sidecar.read_text(encoding="utf-8"))
        candidate = r"output\optimization\decode_attention\case-round\candidates\adjust-waves"
        data["events"][-1]["output"] = candidate
        write_json(self.sidecar, data)
        journal.migrate(self.log)
        migrated = self.log.read_text(encoding="utf-8")
        self.assertIn(f"## {change['id']} 优化\n\n人工复核 wave 布局。\n\n输出：{candidate}", migrated)
        self.assertNotIn("old-round.zip", migrated)
        self.assertNotIn("old-round.zip", self.sidecar.read_text(encoding="utf-8"))

    def test_case_number_and_analysis_reference_keep_legacy_build_provenance(self):
        root = self.workspace("shaped-baseline", shape="[512,32,128]")
        baseline = journal.ingest(self.log, root, report())
        analysis = journal.append(self.log, {
            "type": "analysis", "operator": baseline["operator"], "build_sha256": baseline["build_sha256"],
            "run_id": baseline["run_id"], "text": "布局重排较多。", "summary": "先减少布局转换。",
            "suggestions": ["验证 wave 布局。"],
        })
        self.assertTrue(analysis["id"].startswith(baseline["case_sha256"][:12] + "/"))
        self.assertEqual(analysis["build_sha256"], baseline["build_sha256"])
        suggestion = journal.append(self.log, {
            "type": "suggestion", "operator": baseline["operator"], "build_sha256": baseline["build_sha256"],
            "text": "Test --num-waves and comment terminator -->", "comparison_run_id": baseline["run_id"],
        })
        self.assertTrue(suggestion["id"].startswith(baseline["case_sha256"][:12] + "/"))
        root = self.workspace(
            "shaped-candidate", proposal=suggestion["id"], comparison=baseline["run_id"], shape="[512,32,128]",
        )
        (root / "output/summary.csv").write_text("kernel,duration\nstage1,50 us\n", encoding="utf-8")
        candidate = journal.ingest(self.log, root, report(50))
        self.assertTrue(candidate["id"].startswith(candidate["case_sha256"][:12] + "/"))
        self.assertEqual(candidate["comparison"]["event_id"], analysis["id"])
        self.assertEqual(candidate["comparison"]["metrics"][0]["speedup"], 2)
        entries, _ = journal._read_journal(self.log)
        text = self.log.read_text(encoding="utf-8")
        self.assertEqual(entries[2], suggestion)
        self.assertNotIn(f"## {suggestion['id']}", text)
        self.assertNotIn("kernelfde-event", text)
        self.assertNotIn("```json", text)
        self.assertIn("总结：先减少布局转换。", text)
        self.assertIn(f"speed-up（相比 {analysis['id']}）", text)

    def test_optimization_records_source_delta_and_candidate_directory_together(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        candidate = r"output\optimization\decode_attention\case-round\candidates\adjust-waves"
        record = {
            "type": "change", "operator": baseline["operator"], "build_sha256": baseline["build_sha256"],
            "proposal_id": suggestion["id"], "text": "调整 wave 布局。", "output": candidate,
        }
        with self.assertRaisesRegex(ValueError, "requires changed operator source"):
            journal.append(self.log, record)
        with self.assertRaisesRegex(ValueError, "candidate directory"):
            journal.append(self.log, dict(record, build_sha256=digest("new code"), output="case-round.zip"))
        case = digest("new code and shape")
        change = journal.append(self.log, dict(record, build_sha256=digest("new code"), case_sha256=case))
        self.assertEqual(change["id"], f"{case[:12]}/0003")
        events, _ = journal._read_journal(self.log)
        text = self.log.read_text(encoding="utf-8")
        self.assertEqual([event["type"] for event in events], ["return", "suggestion", "change"])
        self.assertEqual(events[-1]["output"], candidate)
        self.assertIn(f"输出：{candidate}", text)

    def test_migrate_recovers_markdown_after_interrupted_publication(self):
        record = {"type": "analysis", "operator": "attention", "build_sha256": digest("source"), "text": "首轮。"}
        first = journal.append(self.log, record)
        original = self.log.read_bytes()
        write = journal._atomic_text

        def fail_projection(path, text):
            if path == self.log:
                raise OSError("interrupted Markdown write")
            write(path, text)

        with patch.object(journal, "_atomic_text", side_effect=fail_projection):
            with self.assertRaisesRegex(OSError, "interrupted Markdown write"):
                journal.append(self.log, dict(record, text="第二轮。"))

        self.assertEqual(self.log.read_bytes(), original)
        events, _ = journal._read_journal(self.log)
        self.assertEqual(events[0], first)
        self.assertEqual(events[1]["text"], "第二轮。")
        self.assertEqual(journal.migrate(self.log), events)
        self.assertIn(f"## {events[1]['id']} 分析", self.log.read_text(encoding="utf-8"))
        written = self.log.read_bytes(), self.sidecar.read_bytes()
        self.assertEqual(journal.migrate(self.log), events)
        self.assertEqual((self.log.read_bytes(), self.sidecar.read_bytes()), written)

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
        self.assertEqual(event["kernel_durations"][0]["duration_us"], 100)

    def test_dispatch_timing_evidence_compares_without_optional_gui_csv(self):
        def dispatch_report(root, name, duration):
            path = root / "output" / name
            path.write_text(
                f"Dispatch id,Kernel,XCD,Duration [ms]\n25,stage1,0,{duration}\n26,stage2,0,0.06\n",
                encoding="utf-8",
            )
            measurements = report(duration, "ms")
            measurements["metrics"][0]["evidence"].update(path=f"output/{name}", field="Duration [ms]")
            return measurements

        baseline_root = self.workspace("dispatch-baseline")
        baseline = journal.ingest(self.log, baseline_root, dispatch_report(baseline_root, "dispatch_summary.csv", 1.2))
        self.assertEqual([row["duration_us"] for row in baseline["kernel_durations"]], [1200, 60])

        root = self.workspace("dispatch-candidate", comparison=baseline["run_id"], parent=baseline["manifest_sha256"])
        (root / "output/summary.csv").unlink()
        name = "dispatch_summary_trace2_result1.csv"
        measurements = dispatch_report(root, name, 0.6)
        for change, message in (({"value": 0.5}, "differs from the cited CSV cell"), ({"unit": "us"}, "time unit")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                journal.ingest(self.log, root, dict(measurements, metrics=[dict(measurements["metrics"][0], **change)]))
        candidate = journal.ingest(self.log, root, measurements)
        self.assertEqual(candidate["comparison"]["metrics"][0]["speedup"], 2)
        self.assertEqual([row["duration_us"] for row in candidate["kernel_durations"]], [600, 60])
        self.assertIn(f"output/{name}", candidate["artifacts"])
        self.assertIn("summary.csv", candidate["missing_csv"])
        self.assertEqual(journal.ingest(self.log, root, measurements), candidate)
        path = root / "output" / name
        path.write_text(path.read_text(encoding="utf-8").replace("0.06", "0.075"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different return"):
            journal.ingest(self.log, root, measurements)

    def test_each_cited_dispatch_table_contributes_its_own_duration_rows(self):
        root = self.workspace("multiple-dispatches")
        measurements = dict(report(), metrics=[])
        for trace, duration in ((1, 100), (2, 25)):
            path = f"output/dispatch_summary_trace{trace}_result1.csv"
            (root / path).write_text(f"Dispatch id,Kernel,Duration\n25,stage1,{duration} us\n", encoding="utf-8")
            metric = report(value=duration, launch=f"stage1/launch{trace}")["metrics"][0]
            metric["evidence"].update(path=path, field="Duration")
            measurements["metrics"].append(metric)
        event = journal.ingest(self.log, root, measurements)
        self.assertEqual([row["duration_us"] for row in event["kernel_durations"]], [100, 25])
        self.assertEqual({row["row"] for row in event["kernel_durations"]}, {2})

    def test_benchmark_protocol_is_separate_and_evidence_is_archived(self):
        _, baseline, suggestion = self.baseline_and_proposal()
        root = self.workspace("benchmark-only", proposal=suggestion["id"], comparison=baseline["run_id"])
        benchmark = root / "perf_out/benchmark-only/independent.csv"
        benchmark.parent.mkdir(parents=True)
        benchmark.write_text("case,triton\ncase-a,100\n", encoding="utf-8")
        (root / "output/check.log").write_text("reference passed", encoding="utf-8")
        measurements = report()
        measurements["metrics"][0].update(source="benchmark", evidence={"path": benchmark.relative_to(root).as_posix()})
        measurements["correctness"].update(path="output/check.log")
        event = journal.ingest(self.log, root, measurements)
        self.assertEqual(event["comparison"]["reason"], "no_matching_time_metrics")
        self.assertIn("output/check.log", event["artifacts"])
        self.assertIn("perf_out/benchmark-only/independent.csv", event["artifacts"])


if __name__ == "__main__":
    unittest.main()
