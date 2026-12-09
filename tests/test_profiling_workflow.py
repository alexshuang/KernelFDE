import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT / "skills/standalone-triton-op/scripts/profile_workspace.py"
JOURNAL = PROJECT / "skills/kernel-optimize/scripts/optimization_log.py"
ENVIRONMENT = {
    "device": {"arch": "gfx938", "compute_units": 72, "name": "test HCU"},
    "runtime": {"backend": "hip", "torch": "test", "triton": "test"},
}


def run(script, *arguments, cwd=None):
    result = subprocess.run(
        [sys.executable, script, *map(str, arguments)],
        cwd=cwd,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode:
        raise AssertionError(f"{script.name} failed: {result.stderr}\n{result.stdout}")
    return result.stdout.strip()


def git(root, *arguments):
    return subprocess.check_output(
        ["git", "-C", str(root), *map(str, arguments)],
        env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
    )


def put_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def returned_run(root, duration):
    token = run(root / "profile_workspace.py", "begin", root)
    output = root / "output"
    output.mkdir()
    environment = put_json(output / "profile-environment.json", ENVIRONMENT)
    (output / "summary.csv").write_text(f"kernel,Duration (us)\ncompute,{duration}\n", encoding="utf-8")
    (output / "details.csv").write_text("kernel,metric,value\ncompute,example,1\n", encoding="utf-8")
    (output / "thread_trace.csv").write_text("pc,cycles\n10,12\n", encoding="utf-8")
    (output / "compute.amdgcn").write_text("buffer_load_dword\n", encoding="utf-8")
    (output / "correctness.txt").write_text("Selected PT and effective configuration: passed\n", encoding="utf-8")
    (output / "configs").mkdir()
    put_json(output / "configs/compute.json", {"config": {"num_warps": 4}})
    run(root / "profile_workspace.py", "finish", root, "--token", token, "--environment", environment)
    return output


def report(output, value):
    return put_json(
        output / "report.json",
        {
            "correctness": {"status": "passed", "evidence": "Reference checked", "path": "output/correctness.txt"},
            "metrics": [
                {
                    "source": "xcompute",
                    "kernel": "compute",
                    "launch": "main",
                    "protocol": "test xprof duration",
                    "case": "recorded-input",
                    "value": value,
                    "unit": "us",
                    "evidence": {"path": "output/summary.csv", "row": 2, "field": "Duration (us)"},
                }
            ],
        },
    )


class ProfilingWorkflowTest(unittest.TestCase):
    def test_independent_and_combined_packages_preserve_git_history(self):
        with tempfile.TemporaryDirectory(prefix="kernelfde-") as directory:
            root = Path(directory)
            baseline = root / "baseline"
            baseline.mkdir()
            (baseline / "inputs").mkdir()
            pt = b"Recorded input fixture\x00\xff"
            (baseline / "inputs/example.pt").write_bytes(pt)
            changes = {"query": 2, "cache": 3, "launch": 4}
            sources = [f"{name}.py" for name in changes]
            for source in sources:
                (baseline / source).write_text("FACTOR = 1\n", encoding="utf-8")
            (baseline / "prof.py").write_text(
                "from pathlib import Path\n"
                "import query, cache, launch\n"
                "assert (Path(__file__).parent / 'inputs/example.pt').is_file()\n"
                "print(query.FACTOR * cache.FACTOR * launch.FACTOR)\n",
                encoding="utf-8",
            )
            (baseline / "prof.sh").write_bytes(
                b'#!/usr/bin/env bash\nset -e\ncd -- "$(dirname -- "$0")"\n'
                b'"${PROFILING_PYTHON:-python}" prof.py\n'
            )
            shutil.copy2(WORKSPACE, baseline / WORKSPACE.name)
            run(
                WORKSPACE, "seal", baseline, "--operator", "example", "--entry", "compute",
                "--pt", "inputs/example.pt", *(part for source in sources for part in ("--code", source)),
                "--runtime", "prof.py",
                "--runtime", "prof.sh", "--runtime", WORKSPACE.name,
            )
            baseline_head = git(baseline, "rev-parse", "HEAD").decode("ascii").strip()
            self.assertEqual(git(baseline, "rev-list", "--parents", "-1", "HEAD").decode("ascii").split(),
                             [baseline_head])
            tracked_sources = {*sources, "prof.py", "prof.sh", WORKSPACE.name}
            self.assertEqual(set(git(baseline, "ls-files").decode("utf-8").splitlines()), tracked_sources)
            baseline_output = returned_run(baseline, 200)
            baseline_run = json.loads((baseline_output / "profile-run.json").read_text(encoding="utf-8"))
            log = root / "优化日志.md"
            baseline_event = json.loads(run(JOURNAL, "ingest", log, baseline, "--report", report(baseline_output, 200)))

            patches = []
            for name, speedup in (*changes.items(), ("combined", 24)):
                item = put_json(root / "idea.json", {
                    "type": "suggestion",
                    "operator": "example",
                    "build_sha256": baseline_run["build_sha256"],
                    "comparison_run_id": baseline_run["run_id"],
                    "text": f"验证 {name}",
                    "parent": baseline_event["id"],
                })
                run(JOURNAL, "append", log, "--record", item)
                suggestion = json.loads(run(JOURNAL, "show", log))[-1]
                candidate = root / f"candidate-{name}"
                archive = candidate.with_suffix(".zip")
                run(
                    WORKSPACE, "clone", baseline, candidate, "--proposal", suggestion["id"],
                    "--comparison-run", baseline_run["run_id"],
                )
                if name == "combined":
                    git(candidate, "apply", *patches)
                    modified = set(sources)
                else:
                    source = f"{name}.py"
                    (candidate / source).write_text(f"FACTOR = {speedup}\n", encoding="utf-8")
                    modified = {source}
                (candidate / "output").mkdir()
                (candidate / "output/temporary.perf").write_bytes(b"profiling output stays out of Git and ZIP")
                run(WORKSPACE, "package", baseline, candidate, "--zip", archive)
                patch = candidate / "changes.patch"
                if name != "combined":
                    patches.append(patch)
                updated = json.loads((candidate / "profile-manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(updated["parent_git_commit"], baseline_head)
                change = put_json(root / "change.json", {
                    "type": "change",
                    "operator": "example",
                    "build_sha256": updated["build_sha256"],
                    "proposal_id": suggestion["id"],
                    "comparison_run_id": baseline_run["run_id"],
                    "text": f"交付 {name}，真机执行 bash prof.sh",
                    "output": candidate.name,
                })
                run(JOURNAL, "append", log, "--record", change)

                relocated = root / f"relocated-{name}"
                with ZipFile(archive) as bundle:
                    self.assertFalse(any(name.startswith("output/") for name in bundle.namelist()))
                    self.assertIn(".git/HEAD", bundle.namelist())
                    bundle.extractall(relocated)
                copied = next(relocated.rglob("profile-manifest.json")).parent
                head = updated["git_commit"]
                parents = git(copied, "rev-list", "--parents", "-1", "HEAD").decode("ascii").split()
                self.assertEqual(parents, [head, baseline_head])
                self.assertEqual(git(copied, "rev-list", "--count", "HEAD").strip(), b"2")
                self.assertEqual(set(git(copied, "ls-files").decode("utf-8").splitlines()), tracked_sources)
                diff_files = git(copied, "diff", "--name-only", "HEAD^", "HEAD").decode("utf-8").splitlines()
                self.assertEqual(set(diff_files), modified)
                actual_patch = git(
                    copied, "diff", "--binary", "--no-ext-diff", "--no-textconv",
                    "--src-prefix=a/", "--dst-prefix=b/", "HEAD^", "HEAD",
                )
                self.assertEqual((copied / "changes.patch").read_bytes(), actual_patch)
                self.assertEqual(patch.read_bytes(), actual_patch)
                self.assertEqual((copied / "inputs/example.pt").read_bytes(), pt)
                self.assertEqual((copied / "prof.sh").read_bytes(), (baseline / "prof.sh").read_bytes())
                self.assertEqual(run(copied / "prof.py", cwd=root), str(speedup))

                duration = 200 / speedup
                returned = returned_run(copied, duration)
                evidence = report(returned, duration)
                run(JOURNAL, "ingest", log, copied, "--report", evidence)
                saved = log.read_bytes()
                run(JOURNAL, "ingest", log, copied, "--report", evidence)
                self.assertEqual(log.read_bytes(), saved)
                history = json.loads(run(JOURNAL, "show", log))
                self.assertEqual(history[-1]["proposal_id"], suggestion["id"])
                comparison = history[-1]["comparison"]
                self.assertEqual(comparison["status"], "compared")
                self.assertEqual(comparison["event_id"], baseline_event["id"])
                self.assertAlmostEqual(comparison["metrics"][0]["speedup"], speedup)

            self.assertEqual(git(baseline, "rev-parse", "HEAD").decode("ascii").strip(), baseline_head)
            for source in sources:
                self.assertEqual((baseline / source).read_text(encoding="utf-8"), "FACTOR = 1\n")
