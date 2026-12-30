"""Host-side deployment workflow using a miniature sealed optimization workspace."""

from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from test_deploy_cases import BENCH, TUNE, dump

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/kernel-deploy/scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import deploy
    import release_package as package
    from release_files import apply_patch_bytes
finally:
    sys.path.pop(0)


OP = "decode_attention_fwd"
KERNEL = "decode_attention.py"
CONFIG = "configs/grouped_kernel-device=gfx938_cu72.json"
LEGACY_CONFIG = CONFIG.replace("configs/", "config/")
LOADER = b'from pathlib import Path\n_CONFIG_DIR = Path(__file__).resolve().parent / "configs"\n'
LEGACY_LOADER = LOADER.replace(b'"configs"', b'"config"')
INPUT = "inputs/decode_attention_fwd-001122334455.pt"
KEY = "(8, 8, 4)"
OPTS = {"num_warps": 1, "num_stages": 1, "BLOCK_N": 64}


def seal(source, config=CONFIG):
    manifest = dict(schema_version=1, operator=OP, entry=OP, proposal_id=None, comparison_run_id=None,
                    pt_path=INPUT, fixed_config_dir=config.split("/")[0],
                    required_files=[{"path": name, "role": role} for name, role in (
                        (KERNEL, "code"), ("helper.py", "code"), (INPUT, "input_pt"),
                        ("bench_decode_attention.py", "runtime"), ("tune_decode_attention.py", "code"),
                        (config, "runtime"))])
    (source / "profile-manifest.json").write_bytes(deploy.encode(deploy.workspace._materialize(source, manifest)))


def evidence(run, regression=None):
    """Construct a CPU fixture. Never used for publishing the real package."""
    plan = deploy.load(run, "deploy.json")
    measurements = []
    for (candidate, control, name), spec in deploy.run_deploy._pairs(plan):
        def sample(role, us):
            options = plan["configs"][f"{role}/{CONFIG}"][KEY]
            return dict(correctness="passed", rows=spec["batch"], max_abs_error=0,
                        route=[dict(kernel="grouped_kernel", key=KEY, options=options,
                                    block_n=64, fused=True, trusted=False)], p50_us=[us] * 3)
        latency = 105 if candidate == regression and control == "baseline" else 99
        measurements.append(dict(candidate=candidate, reference=control, case=name, control=sample(control, 100),
                                 trial=sample("candidates/" + candidate, latency)))
    report = dict(schema_version=1, id=run.name, deploy_sha256=deploy.digest(deploy.encode(plan)),
                  environment=dict(device="GPU", label="gfx938_cu72", torch="2", triton="3", runtime="ROCm"),
                  protocol=deploy.run_deploy.PROTOCOL, run_id="c" * 32, measurements=measurements)
    archive = run / "simulated-return.zip"
    with ZipFile(archive, "w") as result:
        result.writestr("results.json", deploy.encode(report))
    return archive


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        output = patch.object(deploy, "OUTPUT", self.root)
        output.start()
        self.addCleanup(output.stop)
        self.source = self.root / "src"
        self.dest = self.root / "release" / OP
        deploy.publish(self.source, {}, {
            KERNEL: LOADER + b"from .helper import scale\ndef decode_attention_fwd(x):\n    return scale(x)\n",
            "helper.py": b"def scale(x): return x\n",
            "bench_decode_attention.py": BENCH.encode(),
            "tune_decode_attention.py": TUNE.encode(),
            CONFIG: deploy.encode({"config": {KEY: OPTS}, "timings": {}, "path": "/input/cache"}),
            "prof.py": b"raise AssertionError\n",
        })
        dump(self.source / INPUT)
        seal(self.source)

    def assert_source_patch(self, run, candidate):
        source = deploy.verified(self.source, deploy.load(run, "manifest.json")["origin"])
        root = run / "candidates" / candidate
        change = (root / "changes.patch").read_bytes()
        staged = deploy.load(run, "manifest.json")["staged"].keys() - {"changes.patch"}
        self.assertEqual(apply_patch_bytes(source, change), deploy.read_files(root, staged))
        self.assertFalse((run / "changes.patch").exists())
        self.assertFalse((run / "source.patch").exists())
        return change

    def test_first_release_replay_idempotence_and_rollback(self):
        run = deploy.prepare(self.source)
        self.assertFalse(self.dest.exists())
        change = self.assert_source_patch(run, "merged")
        self.assertIn(b"RECORDED_CASES", change)
        self.assertIn(b"/input/cache", change)
        self.assertEqual(deploy.release(run), self.dest)
        manifest = deploy.load(run, "manifest.json")
        self.assertEqual(manifest["status"], "published")
        self.assertFalse(manifest["device_verified"])
        self.assertEqual((self.dest / KERNEL).read_bytes(), (self.source / KERNEL).read_bytes())
        self.assertEqual(deploy.load(self.dest, CONFIG), {"config": {KEY: OPTS}})
        self.assertFalse((self.dest / "inputs").exists())
        self.assertFalse((self.dest / "prof.py").exists())
        self.assertEqual(set(manifest["published"]), set(manifest["origin"]) | {"changes.patch"})
        self.assertIn("changes.patch", manifest["changed"])
        self.assertEqual(deploy.verified(self.dest, manifest["published"])["changes.patch"], change)
        self.assertFalse((run / "changes.patch").exists())
        self.assertFalse((run / "source.patch").exists())
        another = deploy.prepare(self.source)
        deploy.release(another)
        repeated = deploy.load(another, "manifest.json")
        self.assertEqual(repeated["status"], "unchanged")
        self.assertEqual(repeated["changed"], [])
        self.assertEqual(repeated["published"], manifest["published"])
        self.assertEqual((another / "candidates/merged/changes.patch").read_bytes(), change)
        self.assertEqual((self.dest / "changes.patch").read_bytes(), change)
        (self.dest / "owner.txt").write_text("keep")
        deploy.rollback(run)
        self.assertFalse((self.dest / KERNEL).exists())
        self.assertFalse((self.dest / "changes.patch").exists())
        self.assertEqual((self.dest / "owner.txt").read_text(), "keep")
        self.assertEqual(deploy.load(run.parent, deploy.EVENTS)[-1]["status"], "rolled_back")

    def make_legacy(self, root):
        (root / "configs").rename(root / "config")
        kernel = root / KERNEL
        kernel.write_bytes(kernel.read_bytes().replace(LOADER, LEGACY_LOADER))

    def test_legacy_source_migrates_loader_and_patch_without_mutating_input(self):
        self.make_legacy(self.source)
        seal(self.source, LEGACY_CONFIG)
        run = deploy.prepare(self.source)
        info = deploy.load(run, "manifest.json")
        self.assertIn(LEGACY_CONFIG, info["origin"])
        self.assertIn(CONFIG, info["source_files"])
        self.assertIn(CONFIG, info["staged"])
        change = self.assert_source_patch(run, "merged")
        self.assertIn(LEGACY_CONFIG.encode(), change)
        self.assertIn(CONFIG.encode(), change)
        deploy.release(run)
        original = deploy.verified(self.source, info["origin"])
        self.assertIn(LEGACY_LOADER, original[KERNEL])
        for root in (run / "source", run / "candidates/merged", self.dest):
            self.assertIn(LOADER, (root / KERNEL).read_bytes())
            self.assertFalse((root / "config").exists())
            self.assertEqual(deploy.load(root, CONFIG), {"config": {KEY: OPTS}})
        again = deploy.prepare(self.source)
        self.assertFalse(deploy.load(again, "manifest.json")["review"])
        deploy.release(again)
        self.assertEqual(deploy.load(again, "manifest.json")["status"], "unchanged")

    def test_legacy_target_migration_replay_and_exact_rollback(self):
        deploy.release(deploy.prepare(self.source))
        self.make_legacy(self.dest)
        other = "grouped_kernel/grouped_kernel-device=gfx938_cu96.json"
        extra = deploy.encode({"config": {"(1,)": OPTS}})
        deploy.publish(self.dest, {}, {"config/" + other: extra})
        previous = {KEY: dict(OPTS, num_warps=2), "(5,)": OPTS}
        (self.dest / LEGACY_CONFIG).write_bytes(deploy.encode({"config": previous}))
        run = deploy.prepare(self.source)
        info = deploy.load(run, "manifest.json")
        original = deploy.verified(self.dest, info["baseline"])
        self.assertIn(LEGACY_CONFIG, original)
        self.assertEqual(deploy.verified(run / "baseline", info["baseline"]), original)
        self.assertTrue(info["review"])
        archive = deploy.pack(run)
        replay = self.root / "replay"
        with ZipFile(archive) as bundle:
            self.assertFalse(any("/config/" in n for n in bundle.namelist()))
            for role in ("baseline", "source", "candidates/merged"):
                self.assertIn(LOADER, bundle.read(f"{role}/{KERNEL}"))
            bundle.extractall(replay)
        plan = deploy.load(run, "deploy.json")
        deploy.run_deploy._verify(replay, plan)
        self.assertEqual(plan["configs"][f"baseline/{CONFIG}"], previous)
        self.assertEqual(deploy.verified(run / "baseline", info["baseline"]), original)
        deploy.release(run, evidence(run))
        self.assertFalse((self.dest / "config").exists())
        self.assertIn(LOADER, (self.dest / KERNEL).read_bytes())
        self.assertEqual(deploy.load(self.dest, CONFIG)["config"], {KEY: OPTS, "(5,)": OPTS})
        self.assertEqual((self.dest / "configs" / other).read_bytes(), extra)
        self.assertIn(LEGACY_CONFIG, deploy.load(run, "manifest.json")["changed"])
        drift = self.dest / "configs/another-device=gfx938_cu72.json"
        drift.write_bytes(extra)
        with self.assertRaisesRegex(ValueError, "Destination has changed"):
            deploy.rollback(run)
        drift.unlink()
        deploy.rollback(run)
        self.assertEqual(deploy.verified(self.dest, info["baseline"]), original)
        self.assertFalse((self.dest / "configs").exists())

    def test_dual_roots_drift_and_candidate_loader_guard(self):
        raw = (self.source / CONFIG).read_bytes()
        with self.assertRaisesRegex(ValueError, "Conflicting configuration directories"):
            package.merge_configs({}, {CONFIG: raw, "config/other-device=gfx938_cu96.json": raw}, {})
        deploy.publish(self.source, {}, {LEGACY_CONFIG: raw})
        with self.assertRaises(ValueError):
            deploy.prepare(self.source)
        (self.source / LEGACY_CONFIG).unlink()
        run = deploy.prepare(self.source)
        candidate = run / "candidates/merged" / KERNEL
        code = candidate.read_bytes()
        candidate.write_bytes(code.replace(LOADER, LEGACY_LOADER))
        with self.assertRaisesRegex(ValueError, "loader"):
            deploy.pack(run)
        candidate.write_bytes(code)
        deploy.release(run)
        self.make_legacy(self.dest)
        run = deploy.prepare(self.source)
        self.assertFalse(deploy.load(run, "manifest.json")["review"])
        deploy.publish(self.dest, {}, {"configs/other-device=gfx938_cu96.json": raw})
        with self.assertRaises(ValueError):
            deploy.prepare(self.source)
        with self.assertRaises(ValueError):
            deploy.release(run)
        self.assertIn(LEGACY_LOADER, (self.dest / KERNEL).read_bytes())

    def test_new_case_shared_config_and_dependency_conflict(self):
        deploy.release(deploy.prepare(self.source))
        first_patch = (self.dest / "changes.patch").read_bytes()
        helper = self.dest / "helper.py"
        helper.write_text("def scale(x): return x * 1\n")
        dump(self.source / "inputs/other.pt", lengths=(4, 4))
        run = deploy.prepare(self.source)
        self.assertFalse(deploy.load(run, "manifest.json")["review"])
        self.assertEqual((run / "baseline/changes.patch").read_bytes(), first_patch)
        deploy.release(run)
        self.assertEqual(len(deploy.load(run, "cases.json")["new"]), 2)
        info = deploy.load(run, "manifest.json")
        self.assertEqual(info["changed"], ["bench_decode_attention.py", "changes.patch"])
        current = self.assert_source_patch(run, "merged")
        self.assertNotEqual(current, first_patch)
        self.assertEqual((self.dest / "changes.patch").read_bytes(), current)
        self.assertIn("* 1", helper.read_text())
        deploy.rollback(run)
        self.assertEqual(deploy.verified(self.dest, info["baseline"])["changes.patch"], first_patch)
        self.assertIn("* 1", helper.read_text())
        helper.write_text("def scale(x, y): return y\n")
        with self.assertRaisesRegex(ValueError, "Incompatible local dependency"):
            deploy.prepare(self.source)

    def test_config_conflict_return_and_rejection(self):
        deploy.release(deploy.prepare(self.source))
        (self.source / CONFIG).write_bytes(deploy.encode({"config": {KEY: dict(OPTS, num_warps=2)}}))
        seal(self.source)
        run = deploy.prepare(self.source)
        with self.assertRaisesRegex(ValueError, "device verification"):
            deploy.release(run)
        archive = deploy.pack(run)
        with ZipFile(archive) as bundle:
            self.assertTrue({"run_deploy.py", "correctness_check.py", "deploy.json"} <= set(bundle.namelist()))
            self.assertFalse(any(n.endswith(".pt") for n in bundle.namelist()))
        with self.assertRaisesRegex(ValueError, "No eligible"):
            deploy.release(run, evidence(run, regression="merged"))
        self.assertEqual(deploy.load(self.dest, CONFIG)["config"][KEY], OPTS)
        deploy.release(run, evidence(run))
        self.assertEqual(deploy.load(self.dest, CONFIG)["config"][KEY]["num_warps"], 2)
        self.assertTrue(deploy.load(run, "manifest.json")["device_verified"])

    def test_pack_refreshes_each_candidate_and_publishes_the_winning_patch(self):
        deploy.release(deploy.prepare(self.source))
        run = deploy.prepare(self.source)
        merged = run / "candidates/merged"
        original = (merged / "changes.patch").read_bytes()
        dispatched = run / "candidates/dispatched"
        shutil.copytree(merged, dispatched)
        for root in (merged, dispatched):
            kernel = root / KERNEL
            kernel.write_bytes(kernel.read_bytes() + f"# {root.name} integration\n".encode())
        cases = deploy.load(run, "cases.json")
        routes = {name: ["grouped_kernel"] for name in cases["old"].keys() | cases["new"].keys()}
        (run / "routes.json").write_bytes(deploy.encode({"dispatched": routes}))
        deploy.pack(run, "compare both implementations")
        merged_patch = self.assert_source_patch(run, "merged")
        dispatched_patch = self.assert_source_patch(run, "dispatched")
        self.assertEqual(len({original, merged_patch, dispatched_patch}), 3)
        deploy.release(run, evidence(run, regression="merged"))
        info = deploy.load(run, "manifest.json")
        self.assertEqual(info["winner"], "dispatched")
        self.assertEqual(deploy.verified(self.dest, info["published"])["changes.patch"], dispatched_patch)
        self.assertEqual((self.dest / KERNEL).read_bytes(), (dispatched / KERNEL).read_bytes())
        self.assertFalse((run / "changes.patch").exists())
        self.assertFalse((run / "source.patch").exists())

    def test_tampered_candidate_patch_is_rejected(self):
        run = deploy.prepare(self.source)
        (run / "candidates/merged/changes.patch").write_bytes(b"edited")
        with self.assertRaises(ValueError):
            deploy.release(run)
        self.assertFalse(self.dest.exists())

    def test_edited_candidate_must_match_device_evidence(self):
        deploy.release(deploy.prepare(self.source))
        kernel = self.source / KERNEL
        kernel.write_bytes(kernel.read_bytes() + b"# new implementation\n")
        seal(self.source)
        run = deploy.prepare(self.source)
        staged = run / "candidates/merged" / KERNEL
        self.assertNotEqual(staged.read_bytes(), kernel.read_bytes())
        with self.assertRaisesRegex(ValueError, "merge"):
            deploy.pack(run)
        shutil.copyfile(kernel, staged)
        deploy.pack(run, "integrated upstream change")
        staged.write_bytes(staged.read_bytes() + b"# edit after measurement\n")
        with self.assertRaisesRegex(ValueError, "differs from verified"):
            deploy.release(run, evidence(run))
        self.assertNotEqual((self.dest / KERNEL).read_bytes(), staged.read_bytes())

    def test_partial_package_drift_and_manifest(self):
        library = self.root / "custom"
        dest = library / OP
        dest.mkdir(parents=True)
        (dest / "owner.txt").write_text("keep")
        shutil.copyfile(self.source / "helper.py", dest / "helper.py")
        run = deploy.prepare(self.source, library=library)
        self.assertEqual(deploy.release(run), dest)
        (dest / "tune_decode_attention.py").unlink()
        run = deploy.prepare(self.source, dest=dest)
        deploy.release(run)
        self.assertEqual(deploy.load(run, "manifest.json")["changed"], ["tune_decode_attention.py"])
        run = deploy.prepare(self.source, dest=dest)
        (dest / KERNEL).write_bytes(b"local edit\n")
        with self.assertRaisesRegex(ValueError, "Destination has changed"):
            deploy.release(run)
        self.assertEqual((dest / KERNEL).read_bytes(), b"local edit\n")
        with self.assertRaisesRegex(ValueError, "separate"):
            deploy.prepare(self.source, dest=self.source / "release")
        (self.source / "helper.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            deploy.prepare(self.source)

    def test_config_shapes_and_provenance_guard(self):
        aggregate = {"config": {"grouped_kernel": {"gfx938_cu72": {KEY: OPTS}}}, "paths": {}}
        direct = {"config": {KEY: OPTS}, "path": "/local"}
        for name, obj in (("config/config.json", aggregate), ("configs/grouped_kernel/gfx938_cu72/config.json", direct)):
            files, _ = package.merge_configs({}, {name: deploy.encode(obj)}, {})
            self.assertEqual(json.loads(files[CONFIG]), {"config": direct["config"]})
            more = {CONFIG: deploy.encode({"config": {"(42,)": OPTS}})}
            merged, _ = package.merge_configs({name: deploy.encode(obj)}, more, {})
            mirror = name.replace("config/", "configs/", 1)
            self.assertEqual(set(json.loads(merged[mirror])), {"config"})
            self.assertEqual(set(json.loads(merged[CONFIG])["config"]), {KEY, "(42,)"})
            self.assertEqual(package.merge_configs(merged, more, {}), (merged, []))
        other = {"old": {"Lk": 8, "Lv": 8, "q_heads": 4, "kv_heads": 1, "page_size": 4}}
        stage1 = "_fwd_grouped_kernel_stage1"
        self.assertFalse(package._may_affect(stage1, str((16, 8, 4, 4) + (0,) * 10), other))
        self.assertTrue(package._may_affect(stage1, str((8, 8, 4, 4) + (0,) * 10), other))
        run = deploy.prepare(self.source)
        (run / "candidates/merged" / KERNEL).write_bytes((self.source / KERNEL).read_bytes() + b"# saved.pt\n")
        with self.assertRaisesRegex(ValueError, "provenance"):
            deploy.release(run)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
