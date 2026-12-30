import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts"
sys.path.insert(0, str(SCRIPTS))
import profile_workspace as workspace
import render_profiling as profiling


REPLAY_TEST = """
from pathlib import Path
from types import SimpleNamespace
import os
import runpy
import sys

script = Path(sys.argv[1])
sys.path.insert(0, str(script.parent))
sys.argv = [str(script), *sys.argv[2:]]

class Replay:
    def replay_all(self):
        assert Path(os.environ['TRITON_DUMP_DIR']) == Path.cwd() == script.parent
        print('replay')

    def benchmark(self, *, save_path):
        assert Path(save_path).is_dir()
        print(f'bench {save_path}')

def replay_inputs(target):
    assert target() == 'from tune'
    return Replay()

def write_environment(destination):
    assert destination == script.parent / 'output/profile-environment.json'

sys.modules['tritonx'] = SimpleNamespace(replay_inputs=replay_inputs)
sys.modules['profile_environment'] = SimpleNamespace(write_profile_environment=write_environment)
runpy.run_path(str(script), run_name='__main__')
"""


class ProfilingTemplateTests(unittest.TestCase):
    def test_packaged_module_keeps_configs_next_to_the_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original"
            (source / "pkg/config").mkdir(parents=True)
            (source / "inputs").mkdir()
            (source / "inputs/op-a1.pt").write_bytes(b"pt")
            (source / profiling.COLLECTOR).write_bytes(b"# collector\n")
            (source / "pkg/op.py").write_bytes(b'_CONFIG_DIR = Path(__file__).resolve().parent / "config"\n')
            (source / "pkg/tune_op.py").write_bytes(b"def op(): pass\n")
            path = "pkg/config/work-device=gfx938_cu72.json"
            data = b'{"config":{"(1,)":{"num_warps":4}}}'
            (source / path).write_bytes(data)
            fixed = root / "fixed"
            result = profiling.prepare(source, fixed, fixed_module="pkg.op", tune_module="pkg.tune_op",
                                       operator="op", entry="op", pt="inputs/op-a1.pt",
                                       code=["pkg/op.py", "pkg/tune_op.py"], runtime=[path],
                                       frozen_configs=source / "pkg/config")
            self.assertEqual(result["fixed_config_dir"], "pkg/configs")
            self.assertFalse((fixed / "pkg/config").exists())
            self.assertIn(b'/ "configs"', (fixed / "pkg/op.py").read_bytes())
            self.assertEqual((fixed / "pkg/configs/work-device=gfx938_cu72.json").read_bytes(), data)
            self.assertEqual(workspace.load_verified(fixed), result)

    def test_migrate_native_and_replace_only_with_verified_retune(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "legacy"
            old = {
                "work-device=gfx938_cu72.json": b'{"config":{"(1,)":{"num_warps":4},"(2,)":{"num_warps":8}}}',
                "nested/unused-device=gfx938_cu72.json": b'{"config":{"(3,)":{"num_warps":2}}}',
            }
            native = b'_CONFIG_DIR = Path(__file__).resolve().parent / "config"\n'
            files = {
                "inputs/op-a1.pt": b"test input",
                "case.py": native,
                "tune_case.py": b"def op(): pass\n",
                profiling.COLLECTOR: b"# case collector\n",
                **{f"config/{name}": data for name, data in old.items()},
            }
            for name, data in files.items():
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            original = workspace.seal(
                source, operator="op", entry="op", pt="inputs/op-a1.pt", code=["case.py", "tune_case.py"],
                runtime=[profiling.COLLECTOR, *(f"config/{name}" for name in old)], fixed_config_dir="config",
            )
            options = {"fixed_module": "case", "tune_module": "tune_case"}
            fixed = root / "fixed"
            migrated = profiling.prepare(source, fixed, frozen_configs=source / "config", **options)
            self.assertEqual(workspace.load_verified(source), original)
            self.assertEqual((source / "case.py").read_bytes(), native)
            self.assertEqual(workspace.snapshot_config_files(fixed / "configs"), old)
            self.assertEqual(migrated["fixed_config_dir"], "configs")
            self.assertIn(b'/ "configs"', (fixed / "case.py").read_bytes())
            self.assertFalse((fixed / "config").exists())
            self.assertEqual(workspace._git(fixed, "rev-parse", "HEAD^").stdout.decode().strip(),
                             workspace._head(source))

            winners = fixed / "output/configs"
            winners.mkdir(parents=True)
            name = "work-device=gfx938_cu72.json"
            data = b'{"config":{"(1,)":{"num_warps":1}}}\n'
            (winners / name).write_bytes(data)
            verified = workspace._effective_configs(fixed)
            promoted = root / "promoted"
            with self.assertRaisesRegex(ValueError, "verified autotune winners"):
                profiling.prepare(fixed, promoted, frozen_configs=winners, verified_configs=[], **options)
            self.assertFalse(promoted.exists())
            manifest = profiling.prepare(fixed, promoted, frozen_configs=winners, verified_configs=verified, **options)
            self.assertEqual(workspace.snapshot_config_files(fixed / "configs"), old)
            self.assertEqual(workspace.snapshot_config_files(promoted / "configs"), {name: data})
            self.assertFalse((promoted / "configs/nested").exists())
            self.assertFalse((promoted / "config").exists())
            self.assertEqual(manifest, workspace.load_verified(promoted))
            self.assertEqual([item["path"] for item in manifest["required_files"]
                              if item["path"].startswith("configs/")], [f"configs/{name}"])
            workspace._git_baseline(promoted, manifest)
            (source / "config/unlisted.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "sealed inventory"):
                profiling.prepare(source, root / "invalid", frozen_configs=source / "config", **options)
            self.assertFalse((root / "invalid").exists())

    def test_replay_mode_and_optional_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "profiling-case"
            profiling.render(scripts, tune_module="tune_case", entry="op", environment=["CASE_SETTING=two values"])
            (scripts / "tune_case.py").write_text("def op():\n    return 'from tune'\n", encoding="utf-8")
            args = [sys.executable, "-B", "-c", REPLAY_TEST, str(scripts / "prof.py")]
            replay = subprocess.check_output(args, cwd=root, text=True)
            benchmark = subprocess.check_output([*args, "--bench"], cwd=root, text=True)
            self.assertEqual(replay.splitlines(), ["replay"])
            self.assertEqual(benchmark.splitlines(), ["replay", "bench perf_out/profiling-case"])
            shell = (scripts / "prof.sh").read_bytes()
            self.assertNotIn(b"\r\n", shell)
            self.assertIn(b"export CASE_SETTING='two values'", shell)
            self.assertLess(shell.index(b"python prof.py --bench 2>&1 | tee output/warmup.log"),
                            shell.index(b'"${kernel_filter[@]}" python prof.py 2>&1 | tee "$profile_output/xprof.log"'))
            self.assertLess(shell.index(b'xcu stats -P "$trace"'), shell.rindex(b"finish_run"))

    def test_profile_only_extends_successful_benchmark_without_overwriting_evidence(self):
        bash = shutil.which("bash")
        if os.name == "nt":
            git = shutil.which("git")
            bash = Path(git).parent.parent / "bin/bash.exe" if git else None
        if not bash or not Path(bash).is_file():
            self.skipTest("Bash is not available")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def put(name, data):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data.encode("utf-8"))
                return path

            put("inputs/op-a1.pt", "selected PT")
            put("tune_case.py", "op = None\n")
            profiling.render(root, tune_module="tune_case", entry="op", full_capture=True)
            shutil.copyfile(SCRIPTS / "profile_workspace.py", root / "profile_workspace.py")
            shutil.copyfile(SCRIPTS / "profile_environment.py", root / "runtime_profile_environment.py")
            put("profile_environment.py", """\
import runpy
import subprocess
import sys

from pathlib import Path

def write_profile_environment(path):
    path.write_text('{"device":{"name":"fake HCU"},"runtime":{"backend":"hip"}}')

if __name__ == '__main__':
    run = subprocess.run

    def mock_opt_config_cli(command, *args, **kwargs):
        assert command[0] == 'opt_config_cli'
        return run([sys.executable, 'mock_opt_config_cli.py', *command[1:]], *args, **kwargs)

    subprocess.run = mock_opt_config_cli
    runpy.run_module('runtime_profile_environment', run_name='__main__')
""")
            put("mock_opt_config_cli.py", """\
import json
from pathlib import Path
import sys

assert sys.argv[1] == 'export'
if sys.argv[2:] == ['--help']:
    print('-f --device')
else:
    assert sys.argv[2:6] == ['-k', 'test_kernel', '-f', 'config,path']
    assert sys.argv[8:] == ['--device', 'gfx938_cu72']
    destination = Path(sys.argv[7]) / 'test_kernel-device=gfx938_cu72.json'
    destination.write_text(json.dumps({'config': {'(1,)': {'num_warps': 1}}, 'path': {'(1,)': 'ir'}}))
""")
            put("tritonx.py", """\
import os
from pathlib import Path

cache = Path(os.environ['TRITON_CACHE_DIR'])

class Replay:
    def replay_all(self):
        assert os.environ['TRITON_HCUTUNE'] == '1'
        assert cache.is_dir()

    def benchmark(self, *, save_path):
        assert not (cache / 'benchmarked').exists()
        (cache / 'benchmarked').touch()
        (Path(save_path) / 'time.csv').write_text('triton\\n5\\n')
        winners = cache / 'configs/test_kernel/gfx938_cu72/run/config.json'
        winners.parent.mkdir(parents=True)
        winners.write_text('{}')
        ir = cache / 'ir'
        ir.mkdir()
        (ir / 'test_kernel.amdgcn').write_text('AMDGCN')

def replay_inputs(target):
    return Replay()
""")
            put(profiling.COLLECTOR, "import sys\nassert sys.argv[1] == 'kernels'\nprint('test_kernel')\n")
            workspace.seal(root, operator="op", entry="op", pt="inputs/op-a1.pt", code=["tune_case.py"],
                           runtime=[*profiling.GENERATED[:2], *profiling.HELPERS[:2], profiling.COLLECTOR,
                                    "runtime_profile_environment.py", "mock_opt_config_cli.py", "tritonx.py"])

            scripts = {
                "python": f'exec {shlex.quote(Path(sys.executable).as_posix())} "$@"\n',
                "opt_config_cli": "exit 1\n",
                "xprof": '''[[ -f "$TRITON_CACHE_DIR/benchmarked" ]]
[[ "$*" != *--kernels* && "${*: -2}" == 'python prof.py' ]]
"${@: -2}"
touch "${*: -3:1}/run.perf"
''',
                "xcu": '''result="$7/mock_results"
mkdir -p "$result/dispatch_1_test_kernel/metrics"
printf 'Dispatch id,Kernel,XCD,Duration [ms]\\n1,test_kernel,0,0.005\\n' > "$result/dispatch_summary.csv"
printf 'Launch\\nWaves,,1\\n' > "$result/dispatch_1_test_kernel/metrics/xcd_0.csv"
[[ -z "$MOCK_XCU_FAIL" ]]
''',
            }
            for name, script in scripts.items():
                put(f"tools/{name}", f"#!/usr/bin/env bash\nset -e\n{script}").chmod(0o755)

            def invoke(*args, environment=None):
                return subprocess.run([str(bash), "-c", 'export PATH="$PWD/tools:$PATH"; bash prof.sh "$@"', "run", *args],
                                      cwd=root, capture_output=True, text=True, env=environment)

            def benchmark():
                launched = invoke("--benchmark")
                self.assertEqual(launched.returncode, 0, launched.stdout + launched.stderr)
                metadata = json.loads((root / "output/profile-run.json").read_bytes())
                self.assertEqual(metadata["environment"]["extra"], {"tuning_mode": "tuned"})
                self.assertEqual(len(metadata["effective_configs"]), 1)
                self.assertFalse((root / "output/test_kernel.amdgcn").exists())
                self.assertFalse((root / "output/dispatch-coverage.json").exists())
                self.assertTrue((root / f".triton-cache.{metadata['run_id']}/benchmarked").is_file())
                return metadata["run_id"]

            def evidence():
                files = [*root.glob("output/**/*"), *root.glob("perf_out/**/*")]
                return {path: path.read_bytes() for path in files if path.is_file()}

            run_id = benchmark()
            before = evidence()
            captured = invoke("--profile-only", run_id)
            self.assertEqual(captured.returncode, 0, captured.stdout + captured.stderr)
            after = evidence()
            self.assertEqual(before, {path: after[path] for path in before})
            self.assertTrue((root / "output/test_kernel.amdgcn").is_file())
            coverage = json.loads((root / "output/dispatch-coverage.json").read_bytes())
            self.assertEqual(coverage["run_id"], run_id)
            self.assertEqual(coverage["trace_paths"], ["output/run.perf"])
            self.assertEqual(coverage["dispatch_summaries"], ["output/dispatch_summary.csv"])
            self.assertFalse(list(root.glob(".triton-cache.*")))

            run_id = benchmark()
            before = evidence()
            failed = invoke("--profile-only", run_id, environment={**os.environ, "MOCK_XCU_FAIL": "1"})
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("retained benchmark output", failed.stderr)
            self.assertEqual(evidence(), before)
            self.assertFalse(list(root.glob(".triton-cache.*")))

            run_id = benchmark()
            before = evidence()
            removed = invoke("--discard-benchmark-cache", run_id)
            self.assertEqual(removed.returncode, 0, removed.stdout + removed.stderr)
            self.assertEqual(evidence(), before)
            self.assertFalse(list(root.glob(".triton-cache.*")))

    def test_manual_copied_native_recipe_uses_committed_tuned_import(self):
        bash = shutil.which("bash")
        if os.name == "nt":
            git = shutil.which("git")
            bash = Path(git).parent.parent / "bin/bash.exe" if git else None
        if not bash or not Path(bash).is_file():
            self.skipTest("Bash is not available")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "manual-20261210101400"
            baseline = root / "baseline"
            (baseline / "inputs").mkdir(parents=True)
            (baseline / "inputs/case.pt").write_bytes(b"selected PT")
            (baseline / "case.py").write_bytes(b"op = 'native'\n")
            (baseline / "tune_case.py").write_bytes(b"op = 'tuned'\n")
            (baseline / "profile_environment.py").write_bytes(b"def write_profile_environment(path):\n"
                                                               b"    path.write_text('{}')\n")
            (baseline / "tritonx.py").write_bytes(b"import os\n"
                                                  b"class Replay:\n"
                                                  b"    def replay_all(self):\n"
                                                  b"        assert os.environ['TRITON_HCUTUNE'] == '1'\n"
                                                  b"    def benchmark(self, *, save_path):\n"
                                                  b"        pass\n"
                                                  b"def replay_inputs(target):\n"
                                                  b"    assert target == 'tuned'\n"
                                                  b"    return Replay()\n")
            profiling.render(baseline, tune_module="tune_case", fixed_module="case", entry="op")
            shutil.copyfile(SCRIPTS / "profile_workspace.py", baseline / "profile_workspace.py")
            workspace.seal(baseline, operator="op", entry="op", pt="inputs/case.pt",
                           code=["case.py", "tune_case.py"],
                           runtime=["prof.py", "prof.sh", "profile_workspace.py", "profile_environment.py", "tritonx.py"])
            manual = root / "candidates" / "my-tune"
            shutil.copytree(baseline, manual)
            plan = {"phase": "round", "round_id": root.name, "candidates": [], "fixed_module": "case",
                    "tune_module": "tune_case", "case_commits": {"baseline": workspace._head(baseline)}}
            (root / "round.json").write_bytes(workspace._json_bytes(plan))
            tools = root / "tools"
            tools.mkdir()
            python = tools / "python"
            executable = shlex.quote(Path(sys.executable).as_posix())
            python.write_bytes(f'#!/usr/bin/env bash\nexec {executable} "$@"\n'.encode())
            python.chmod(0o755)
            prof = manual / "prof.py"
            prof.write_bytes(prof.read_bytes().replace(b"from case import", b"from tune_case import"))
            command = [str(bash), "-c", 'export PATH="$PWD/../../tools:$PATH"; bash prof.sh --bench-only']
            dirty = subprocess.run(command, cwd=manual, capture_output=True, text=True)
            self.assertNotEqual(dirty.returncode, 0)
            self.assertIn("Commit the manual candidate's changes", dirty.stderr)
            self.assertFalse((manual / "output").exists())

            head = workspace._commit_sources(manual, ["prof.py"], "Run the tuning entrypoint")
            captured = subprocess.run(command, cwd=manual, capture_output=True, text=True)
            self.assertEqual(captured.returncode, 0, captured.stdout + captured.stderr)
            manifest = workspace.load_verified(manual)
            self.assertEqual((manifest["git_commit"], manifest["manual"]["mode"]), (head, "tune"))
            run = json.loads((manual / "output/profile-run.json").read_bytes())
            self.assertEqual(run["environment"]["extra"]["tuning_mode"], "tuned")

    def test_prepare_upgrades_shared_runtime_without_mutating_candidate_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw"
            (source / "inputs").mkdir(parents=True)
            (source / "output").mkdir()
            (source / "inputs/op-a1.pt").write_bytes(b"test selected input")
            (source / "inputs/op-b2.pt").write_bytes(b"different input")
            (source / "output/summary.csv").write_text("prior run results", encoding="utf-8")
            (source / "tune_case.py").write_text("def op():\n    return 'from tune'\n", encoding="utf-8")
            (source / "requirements.txt").write_text("tritonx\n", encoding="utf-8")
            (source / profiling.COLLECTOR).write_text("# case-specific collector\n", encoding="utf-8")
            (source / "prof.sh").write_text("legacy recipe\n", encoding="utf-8")

            base = root / "baseline"
            profiling.prepare(source, base, tune_module="tune_case", entry="op", operator="op", pt="inputs/op-a1.pt",
                              code=["tune_case.py"], runtime=["requirements.txt"])
            self.assertEqual((source / "prof.sh").read_text(encoding="utf-8"), "legacy recipe\n")
            self.assertEqual([file.name for file in (base / "inputs").iterdir()], ["op-a1.pt"])
            self.assertFalse((base / "output").exists())
            with self.assertRaisesRegex(ValueError, "fresh baseline"):
                profiling.render(base, tune_module="tune_case", entry="op", environment=["CASE_SETTING=1"], replace=True)

            candidate = root / "candidates" / "variant"
            workspace.clone(base, candidate, proposal="verify-proposal", comparison_run="old-run", shared_input=True)
            (candidate / "tune_case.py").write_text("def op():\n    return 'optimized'\n", encoding="utf-8")
            prior = workspace.package(base, candidate, message="Describe candidate optimization")
            old_manifest = (candidate / workspace.MANIFEST).read_bytes()
            old_script = (candidate / "prof.sh").read_bytes()
            next_base = root / "next-baseline"
            profiling.prepare(candidate, next_base, tune_module="tune_case", environment=["CASE_SETTING=1"])

            current = workspace.load_verified(next_base)
            self.assertEqual(current["build_sha256"], prior["build_sha256"])
            self.assertIsNone(current["proposal_id"])
            self.assertIsNone(current["comparison_run_id"])
            self.assertNotIn("parent_git_commit", current)
            self.assertNotIn("shared_input", current)
            self.assertFalse((next_base / "inputs/op-a1.pt").samefile(base / "inputs/op-a1.pt"))
            self.assertEqual((next_base / "inputs/op-a1.pt").read_bytes(), b"test selected input")
            self.assertFalse((next_base / "changes.patch").exists())
            parent = workspace._git(next_base, "rev-parse", "HEAD^").stdout.decode("ascii").strip()
            self.assertEqual(prior["git_commit"], parent)
            changed = workspace._git_paths(next_base, "diff", "--name-only", "-z", "HEAD^", "HEAD")
            self.assertIn("prof.sh", changed)
            self.assertLessEqual(changed, set(profiling.GENERATED))
            self.assertEqual((candidate / workspace.MANIFEST).read_bytes(), old_manifest)
            self.assertEqual((candidate / "prof.sh").read_bytes(), old_script)
            self.assertEqual(json.loads(old_manifest)["proposal_id"], "verify-proposal")

    def test_profiling_exports_traces_and_benchmark_only_bypasses_profiling_tools(self):
        bash = shutil.which("bash")
        if os.name == "nt":
            git = shutil.which("git")
            bash = Path(git).parent.parent / "bin/bash.exe" if git else None
        if not bash or not Path(bash).is_file():
            self.skipTest("Bash is not available")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            (root / "inputs").mkdir(parents=True)
            (root / "inputs/op-a1.pt").write_bytes(b"selected input")
            profiling.render(root, tune_module="tune_case", entry="op")
            shutil.copyfile(SCRIPTS / "profile_workspace.py", root / "profile_workspace.py")
            (root / "tune_case.py").write_text("op = lambda: None\n", encoding="utf-8")
            (root / "profile_environment.py").write_text(
                "def write_profile_environment(path):\n"
                "    path.write_text('{\"device\": {\"name\": \"stub\"}, \"runtime\": {\"backend\": \"hip\"}}')\n",
                encoding="utf-8",
            )
            (root / "tritonx.py").write_text(
                "from os import environ\n"
                "from pathlib import Path\n"
                "cache = Path(environ['TRITON_CACHE_DIR'])\n"
                "class Replay:\n"
                "    def replay_all(self):\n"
                "        assert cache.is_dir()\n"
                "        assert Path('inputs/op-a1.pt').read_bytes() == b'selected input'\n"
                "        assert environ['TRITON_HCUTUNE'] == '1'\n"
                "        assert environ['TRITON_PRINT_AUTOTUNING'] == '1'\n"
                "        print('replay')\n"
                "    def benchmark(self, *, save_path):\n"
                "        (cache / 'benchmark-done').touch()\n"
                "        (Path(save_path) / 'time.csv').write_text('triton\\n5\\n')\n"
                "def replay_inputs(target):\n"
                "    return Replay()\n",
                encoding="utf-8",
            )
            (root / profiling.COLLECTOR).write_text(
                "import os\nimport sys\n"
                "assert 'MOCK_BENCH_ONLY' not in os.environ\n"
                "if sys.argv[1] == 'kernels':\n    print('stage1,stage2')\n"
                "else:\n    assert sys.argv[-1] == 'stage1,stage2'\n",
                encoding="utf-8",
            )
            workspace.seal(root, operator="op", entry="op", pt="inputs/op-a1.pt", code=["tune_case.py"],
                           runtime=[*profiling.GENERATED[:2], profiling.COLLECTOR, "profile_workspace.py",
                                    "profile_environment.py", "tritonx.py"])

            tools = root / "tools"
            tools.mkdir()
            mocks = {
                "python": f'exec {shlex.quote(Path(sys.executable).as_posix())} "$@"\n',
                "opt_config_cli": "exit 0\n",
                "xprof": '''[[ -f "$TRITON_CACHE_DIR/benchmark-done" ]]
[[ "${*: -2}" == 'python prof.py' ]]
[[ "${*: -4:2}" == "--kernels ${MOCK_XPROF_KERNELS:-stage1,stage2}" ]]
"${@: -2}"
mkdir -p output/nested
touch 'output/trace with spaces.perf'
if [[ -z "$MOCK_XCU_SINGLE_TRACE" ]]; then
    touch output/nested/trace2.perf
fi
''',
                "xcu": '''[[ "$#" -eq 11 && "$1" == stats && "$2" == -P && -f "$3" ]]
[[ "$4" == -S && "$5" == speed_of_light,memory_workload,memory_chart,compute_workload,wave_state,occupancy,instruction_statistics,scheduler_statistics,launch_statistics ]]
[[ "${10}" == --sqtt-sections && "${11}" == dispatch_summary,cu_balance,hot_inst,bubbles ]]
tmp_root="$(cd /tmp && pwd -P)"
[[ "$6" == -D && "$7" == "$tmp_root/kernelfde-xcu."??????/trace* && "$8" == -F && "$9" == csv ]]
[[ -d "$7" && -z "$(ls -A -- "$7")" ]]
result="$7/capture_results"
mkdir -p "$result/sqtt"
printf 'Dispatch id,Kernel,XCD,Duration [ms]\n25,_fwd_grouped_kernel_stage1,0,1.2\n' > "$result/dispatch_summary.csv"
printf 'SQTT diagnostic\n' > "$result/sqtt/dispatch_summary.csv"
if [[ "$3" == 'output/trace with spaces.perf' ]]; then
    [[ -z "$MOCK_XCU_FAILURE" ]]
    if [[ -n "$MOCK_XCU_MISSING_METRICS" ]]; then
        exit 0
    fi
    stage2="$result/dispatch_26__fwd_kernel_stage2/metrics"
    mkdir -p "$stage2"
    printf 'stage2 xcd 0\n' > "$stage2/xcd_0.csv"
    printf 'stage2 xcd 1\n' > "$stage2/xcd_1.csv"
else
    repeated="$result/dispatch_27__fwd_grouped_kernel_stage1/metrics"
    mkdir -p "$repeated"
    printf 'repeated stage1\n' > "$repeated/xcd_0.csv"
fi
stage1="$result/dispatch_25__fwd_grouped_kernel_stage1/metrics"
mkdir -p "$stage1"
printf '%s\n' "$3" > "$stage1/xcd_0.csv"
''',
            }
            for name, script in mocks.items():
                path = tools / name
                path.write_bytes(f"#!/usr/bin/env bash\nset -e\n{script}".encode("utf-8"))
                path.chmod(0o755)
            stamp = "20261207000000"
            cmd = [str(bash), "-c", f'export PATH="$PWD/tools:$PATH"; bash prof.sh {stamp}']

            def assert_temp_removed(run, count):
                exports = [line.rsplit(" to ", 1)[1] for line in run.stdout.splitlines()
                           if line.startswith("Exporting ")]
                self.assertEqual(len(exports), count)
                self.assertEqual(len(set(exports)), count)
                cleanup = subprocess.run(
                    [str(bash), "-c", 'for path do [[ ! -e "${path%/*}" ]] || exit 1; done', "verify", *exports],
                    cwd=root, capture_output=True, text=True,
                )
                self.assertEqual(cleanup.returncode, 0, cleanup.stdout + cleanup.stderr)

            result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            assert_temp_removed(result, 2)
            outputs = root / "output"
            names = {file.name for file in outputs.glob("*.csv")}
            self.assertEqual(names, {
                "_fwd_grouped_kernel_stage1_metrics_xcd_0_trace1_result1_dispatch25.csv",
                "_fwd_grouped_kernel_stage1_metrics_xcd_0_trace1_result1_dispatch27.csv",
                "_fwd_grouped_kernel_stage1_metrics_xcd_0_trace2_result1_dispatch25.csv",
                "_fwd_kernel_stage2_metrics_xcd_0.csv", "_fwd_kernel_stage2_metrics_xcd_1.csv",
                "dispatch_summary_trace1_result1.csv", "dispatch_summary_trace2_result1.csv",
            })
            self.assertEqual((outputs / "_fwd_grouped_kernel_stage1_metrics_xcd_0_trace1_result1_dispatch25.csv")
                             .read_text(encoding="utf-8"), "output/nested/trace2.perf\n")
            self.assertEqual((outputs / "_fwd_grouped_kernel_stage1_metrics_xcd_0_trace1_result1_dispatch27.csv")
                             .read_text(encoding="utf-8"), "repeated stage1\n")
            self.assertEqual((outputs / "dispatch_summary_trace1_result1.csv").read_text(encoding="utf-8"),
                             "Dispatch id,Kernel,XCD,Duration [ms]\n25,_fwd_grouped_kernel_stage1,0,1.2\n")
            self.assertFalse(list(outputs.rglob("*_results")))
            self.assertIn("dispatch_25__fwd_grouped_kernel_stage1/metrics/xcd_0.csv -> output/_fwd_grouped_kernel_stage1_metrics_",
                          (outputs / "xcu.log").read_text(encoding="utf-8"))
            self.assertTrue((root / "output/profile-run.json").is_file())
            self.assertTrue((root / "perf_out" / root.stem / "time.csv").is_file())

            for failure in ("MOCK_XCU_FAILURE", "MOCK_XCU_MISSING_METRICS"):
                failed = subprocess.run(cmd, cwd=root, capture_output=True, text=True,
                                        env={**os.environ, failure: "1"})
                self.assertNotEqual(failed.returncode, 0)
                assert_temp_removed(failed, 2)
                self.assertFalse(list(outputs.glob("*.csv")))
                self.assertFalse((outputs / "profile-run.json").exists())
                self.assertTrue((root / f"output_{stamp}/profile-run.json").is_file())
                self.assertTrue((root / f"perf_out_{stamp}" / root.stem / "time.csv").is_file())
                self.assertFalse((root / ".prof.lock").exists())

            single = subprocess.run(cmd, cwd=root, capture_output=True, text=True,
                                    env={**os.environ, "MOCK_XCU_SINGLE_TRACE": "1",
                                         "KERNELFDE_XPROF_EXTRA_KERNELS": "_checker,_fallback",
                                         "MOCK_XPROF_KERNELS": "stage1,stage2,_checker,_fallback"})
            self.assertEqual(single.returncode, 0, single.stdout + single.stderr)
            assert_temp_removed(single, 1)
            self.assertTrue((outputs / "_fwd_grouped_kernel_stage1_metrics_xcd_0.csv").is_file())
            self.assertTrue((outputs / "dispatch_summary.csv").is_file())

            previous_run = (outputs / "profile-run.json").read_bytes()
            invalid_filter = subprocess.run(cmd, cwd=root, capture_output=True, text=True,
                                            env={**os.environ, "KERNELFDE_XPROF_EXTRA_KERNELS": "_checker,.*"})
            self.assertEqual(invalid_filter.returncode, 2)
            self.assertIn("expects comma-separated kernel identifiers", invalid_filter.stderr)
            self.assertEqual((outputs / "profile-run.json").read_bytes(), previous_run)
            benchmark_tools = root / "benchmark-tools"
            benchmark_tools.mkdir()
            shutil.copy2(tools / "python", benchmark_tools / "python")
            benchmark_stamp = "20261207000001"
            benchmark = subprocess.run(
                [str(bash), "-c", f'export PATH="$PWD/benchmark-tools:/usr/bin:/bin"; '
                 f'bash prof.sh --bench-only {benchmark_stamp}'],
                cwd=root, capture_output=True, text=True, env={**os.environ, "MOCK_BENCH_ONLY": "1"},
            )
            self.assertEqual(benchmark.returncode, 0, benchmark.stdout + benchmark.stderr)
            self.assertEqual({path.name for path in outputs.iterdir()},
                             {"profile-environment.json", "profile-run.json", "warmup.log"})
            self.assertEqual((outputs / "warmup.log").read_text(encoding="utf-8").splitlines(), ["replay"])
            current_run = json.loads((outputs / "profile-run.json").read_bytes())
            self.assertNotEqual(current_run["run_id"], json.loads(previous_run)["run_id"])
            self.assertEqual(current_run["effective_configs"], [])
            self.assertTrue((root / "perf_out" / root.stem / "time.csv").is_file())
            self.assertEqual((root / f"output_{benchmark_stamp}/profile-run.json").read_bytes(), previous_run)
            self.assertTrue((root / f"output_{benchmark_stamp}/dispatch_summary.csv").is_file())
            self.assertTrue((root / f"perf_out_{benchmark_stamp}" / root.stem / "time.csv").is_file())
            self.assertEqual(list(root.glob(".triton-cache.*")), [])
            self.assertFalse((root / ".prof.lock").exists())

            delivery = Path(directory) / "round"
            baseline = delivery / "baseline"
            case = delivery / "candidates/option"
            workspace.copy_baseline(root, baseline)
            workspace.clone(baseline, case, proposal="option", comparison_run="same-round", shared_input=True)
            input_pt = case / "inputs/op-a1.pt"
            input_pt.unlink()
            input_pt.write_bytes(b"../../../baseline/inputs/op-a1.pt")
            shutil.copytree(benchmark_tools, case / benchmark_tools.name)
            linked_benchmark = subprocess.run(benchmark.args, cwd=case, capture_output=True, text=True,
                                              env={**os.environ, "MOCK_BENCH_ONLY": "1"})
            self.assertEqual(linked_benchmark.returncode, 0, linked_benchmark.stdout + linked_benchmark.stderr)
            self.assertTrue(input_pt.samefile(baseline / "inputs/op-a1.pt"))


if __name__ == "__main__":
    unittest.main()
