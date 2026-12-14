import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets/capture_decode.py"
SPEC = importlib.util.spec_from_file_location("kernelfde_capture_decode", SCRIPT)
capture_decode = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture_decode)


class FakeIndptr:
    ndim = 1

    def __init__(self, offsets):
        self.offsets = offsets
        self.shape = (len(offsets),)

    def numel(self):
        return len(self.offsets)

    def __getitem__(self, key):
        return FakeIndptr(self.offsets[key])

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.offsets


def tensor(rows):
    return SimpleNamespace(shape=(rows, 4, 8), dtype="bf16", stride=lambda: (32, 8, 1))


def target(spec, sampling="all"):
    return {"target": spec, "sampling": sampling}


class TritonXCaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = patch.dict(os.environ, {"TRITON_DUMP_DIR": str(self.root)})
        environment.start()
        self.addCleanup(environment.stop)

        self.bench = SimpleNamespace(latency_test_run_once=self.run_once, decode=self.decode, extend=self.extend)
        self.kernel = SimpleNamespace(
            decode_attention_fwd=self.decode_attention_fwd,
            extend_attention_fwd=self.extend_attention_fwd,
            custom_attention=self.custom_attention,
        )
        self.original_hooks = (*vars(self.bench).values(), *vars(self.kernel).values())
        self.layer = None
        self.kernel_calls = []
        self.sampler_calls = []
        self.samples = []
        self.samples_by_function = []
        self.run_profile_steps = []
        self.decode_mismatch = 0
        self.prefill_mismatch = 0
        self.prefill_offsets = ([0, 2, 4], [0, 2, 4])
        self.missing_decode_target = False
        self.empty_output = False
        self.deduplicate = False
        self.custom_target = False
        self.extra_targets = []
        self.kernel_imports = []
        self.modules = {}
        self.q = tensor(2)
        self.kv = tensor(128)
        self.prefill_q = tensor(4)

    def import_kernel(self, module_name):
        self.kernel_imports.append(module_name)
        return self.modules.get(module_name, self.kernel)

    def decode_attention_fwd(self, q, k_buffer, v_buffer, kv_indptr):
        self.kernel_calls.append(("decode", *self.layer))
        return "decoded"

    def extend_attention_fwd(self, q_extend, qo_indptr, k_extend=None, v_extend=None):
        self.kernel_calls.append(("prefill", *self.layer))
        return "extended"

    def custom_attention(self, x, *, step):
        self.kernel_calls.append(("custom", step, *self.layer))
        return x

    def decode(self, step):
        for layer in range(10):
            self.layer = (step, layer)
            if self.custom_target:
                self.assertEqual(self.kernel.custom_attention(self.q, step=step), self.q)
            elif not self.missing_decode_target:
                kv_length = 4096 + step + 1 + self.decode_mismatch
                self.assertEqual(
                    self.kernel.decode_attention_fwd(self.q, self.kv, self.kv, FakeIndptr([0, kv_length, 2 * kv_length])),
                    "decoded",
                )
            # A prefill capture should not accept the same function called from decode.
            self.kernel.extend_attention_fwd(self.prefill_q, FakeIndptr([0, 2, 4]))
            for namespace in self.extra_targets:
                namespace.launch(self.q)

    def extend(self):
        for chunk, offsets in enumerate(self.prefill_offsets):
            query = tensor(offsets[-1])
            for layer in range(10):
                self.layer = (chunk, layer)
                self.assertEqual(
                    self.kernel.extend_attention_fwd(
                        query, FakeIndptr([*offsets[:-1], offsets[-1] + self.prefill_mismatch]), query, query
                    ),
                    "extended",
                )

    def run_once(self, output_len, *, profile, profile_stage, profile_start_step=511):
        self.bench.extend()
        for step in range(output_len - 1):
            if profile and profile_stage == "decode" and step == profile_start_step:
                self.run_profile_steps.append(step)
            self.bench.decode(step)

    def dump_inputs(self, target, *, sampling="all", compress_all=True):
        self.assertTrue(compress_all)
        count = 0

        def dump(*args, **kwargs):
            nonlocal count
            self.sampler_calls.append(self.layer)
            count += 1
            if sampling == "all" or count & (count - 1) == 0:
                self.samples.append(self.layer)
                self.samples_by_function.append((target, self.layer))
                directory = Path(os.environ["TRITON_DUMP_DIR"]) / "inputs"
                directory.mkdir(parents=True, exist_ok=True)
                key = 1 if self.deduplicate else count
                path = directory / f"{target.__name__}-{key}.pt"
                if not path.exists():
                    path.write_bytes(b"" if self.empty_output else b"test-only input data")
            return target(*args, **kwargs)

        return dump

    @contextlib.contextmanager
    def capturing(self, stage, output_len=1024, targets=None, batch_size=2, dump_inputs=None):
        arguments = ["--profile", "--profile-stage", stage, "--batch-size", str(batch_size),
                     "--input-len", "4096", "--output-len", str(output_len)]
        if targets is None:
            sampling = "power_of_2" if stage == "decode" else "all"
            targets = [target(capture_decode.NATIVE_TRITON_GQA[stage], sampling)]
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            patch.object(capture_decode, "import_module", side_effect=self.import_kernel),
            patch.object(capture_decode, "load_dump_inputs", return_value=dump_inputs or self.dump_inputs),
            capture_decode.install_capture(self.bench, stage, arguments, targets),
        ):
            yield output

    def assert_hooks_restored(self):
        for hook, original in zip((*vars(self.bench).values(), *vars(self.kernel).values()), self.original_hooks):
            self.assertIs(hook, original)
        self.assertEqual(os.environ["TRITON_DUMP_DIR"], str(self.root))

    def test_samples_first_layer_of_measured_decode_steps_independent_of_profile(self):
        old = self.root / "inputs" / "decode_attention_fwd-existing.pt"
        old.parent.mkdir()
        old.write_bytes(b"old dump")
        with self.capturing("decode") as output:
            self.bench.latency_test_run_once(32, profile=False, profile_stage="all")
            self.bench.latency_test_run_once(1024, profile=True, profile_stage="decode", profile_start_step=510)

        self.assertEqual(self.run_profile_steps, [510])
        self.assertEqual(self.sampler_calls, [(step, 0) for step in range(1023)])
        self.assertEqual(self.samples, [(2**exponent - 1, 0) for exponent in range(10)])
        self.assertEqual(sum(call[0] == "decode" for call in self.kernel_calls), (31 + 1023) * 10)
        self.assertEqual(len(list(self.root.glob("decode-*/inputs/decode_attention_fwd-*.pt"))), 10)
        self.assertEqual(list(self.root.glob("inputs/decode_attention_fwd-*.pt")), [old])
        self.assertIn("Sampled decode step 511, batch 2, live KV length 4608", output.getvalue())
        self.assertIn("selected 10 decode calls and wrote 10 distinct inputs", output.getvalue())
        self.assertEqual(old.read_bytes(), b"old dump")
        self.assert_hooks_restored()

    def test_prefill_captures_all_measured_chunks_and_excludes_warmup_and_decode(self):
        self.prefill_offsets = ([0, 4096, 6656], [0, 2560])
        with self.capturing("prefill", output_len=2, batch_size=64) as output:
            self.bench.latency_test_run_once(2, profile=False, profile_stage="all")
            self.bench.latency_test_run_once(2, profile=True, profile_stage="prefill")

        self.assertEqual(self.samples, [(chunk, layer) for chunk in range(2) for layer in range(10)])
        self.assertEqual(self.sampler_calls, self.samples)
        self.assertEqual(len(list(self.root.glob("prefill-*/inputs/extend_attention_fwd-*.pt"))), 20)
        self.assertFalse((self.root / "inputs").exists())
        self.assertIn("selected 20 prefill calls and wrote 20 distinct inputs", output.getvalue())
        self.assertEqual(output.getvalue().count("Sampled prefill 6656 query tokens, 2 active requests"), 1)
        self.assertEqual(output.getvalue().count("Sampled prefill 2560 query tokens, 1 active requests"), 1)
        for operand in ("Q", "K", "V"):
            self.assertEqual(output.getvalue().count(f"{operand} shape (6656, 4, 8) dtype bf16"), 1)
            self.assertEqual(output.getvalue().count(f"{operand} shape (2560, 4, 8) dtype bf16"), 1)
        self.assert_hooks_restored()

    def test_native_signature_deduplication_keeps_sample_count_separate(self):
        self.deduplicate = True
        with self.capturing("decode", output_len=5) as output:
            self.bench.latency_test_run_once(5, profile=True, profile_stage="decode")

        self.assertIn("selected 3 decode calls and wrote 1 distinct inputs", output.getvalue())
        self.assert_hooks_restored()

    def test_preexisting_target_files_are_never_reported_as_new_captures(self):
        with self.capturing("decode", output_len=5) as output:
            run_dir, = self.root.glob("decode-*")
            inputs = run_dir / "inputs"
            inputs.mkdir(exist_ok=True)
            cached = inputs / "decode_attention_fwd-1.pt"
            unrelated = inputs / "decode_attention_fwd-unrelated.pt"
            cached.write_bytes(b"existing dump of sample 1")
            unrelated.write_bytes(b"existing dump of a different signature")
            self.bench.latency_test_run_once(5, profile=True, profile_stage="decode")

        capture_prefix = "Captured TritonX input dump "
        captured = [
            Path(line.removeprefix(capture_prefix)).name
            for line in output.getvalue().splitlines()
            if line.startswith(capture_prefix)
        ]
        self.assertEqual(self.samples, [(0, 0), (1, 0), (3, 0)])
        self.assertEqual(captured, ["decode_attention_fwd-2.pt", "decode_attention_fwd-4.pt"])
        self.assertIn("selected 3 decode calls and wrote 2", output.getvalue())
        self.assertEqual(cached.read_bytes(), b"existing dump of sample 1")
        self.assertEqual(unrelated.read_bytes(), b"existing dump of a different signature")
        self.assert_hooks_restored()

    def test_all_preexisting_target_files_in_the_current_run_report_zero_new_captures(self):
        with self.capturing("decode", output_len=2) as output:
            run_dir, = self.root.glob("decode-*")
            inputs = run_dir / "inputs"
            inputs.mkdir(exist_ok=True)
            cached = inputs / "decode_attention_fwd-1.pt"
            cached.write_bytes(b"existing dump of sample 1")
            self.bench.latency_test_run_once(2, profile=True, profile_stage="decode")

        self.assertEqual(self.samples, [(0, 0)])
        self.assertIn("selected 1 decode calls and wrote 0 distinct inputs", output.getvalue())
        self.assertNotIn("Captured TritonX input dump ", output.getvalue())
        self.assertEqual(cached.read_bytes(), b"existing dump of sample 1")
        self.assert_hooks_restored()

    def test_second_run_has_its_own_capture_directory(self):
        with self.capturing("decode", output_len=2) as first_output:
            self.bench.latency_test_run_once(2, profile=True, profile_stage="decode")
        first_capture, = self.root.glob("decode-*/inputs/decode_attention_fwd-1.pt")
        first_capture.write_bytes(b"existing dump from first invocation")

        with self.capturing("decode", output_len=2) as second_output:
            self.bench.latency_test_run_once(2, profile=True, profile_stage="decode")

        second_capture, = set(self.root.glob("decode-*/inputs/decode_attention_fwd-1.pt")) - {first_capture}
        self.assertEqual(self.samples, [(0, 0), (0, 0)])
        self.assertIn("selected 1 decode calls and wrote 1 distinct inputs", first_output.getvalue())
        self.assertIn("selected 1 decode calls and wrote 1 distinct inputs", second_output.getvalue())
        self.assertIn(f"Captured TritonX input dump {second_capture}", second_output.getvalue())
        self.assertNotIn(f"Captured TritonX input dump {first_capture}", second_output.getvalue())
        self.assertEqual(first_capture.read_bytes(), b"existing dump from first invocation")
        self.assertEqual(second_capture.read_bytes(), b"test-only input data")
        self.assertFalse((self.root / "inputs").exists())
        self.assert_hooks_restored()

    def test_existing_tritonx_wrapper_does_not_dump_warmup_or_extra_decode_calls(self):
        native = self.kernel.decode_attention_fwd
        dump_native = self.dump_inputs(native)

        @wraps(native)
        def decorated(*args, dump=True, **kwargs):
            function = dump_native if dump else native
            return function(*args, **kwargs)

        decorated.__decorator_name__ = "dump_inputs"
        with patch.object(self.kernel, "decode_attention_fwd", decorated):
            with self.capturing("decode") as output:
                self.bench.latency_test_run_once(32, profile=False, profile_stage="all")
                self.assertEqual(self.sampler_calls, [])
                self.assertEqual(list(self.root.rglob("*.pt")), [])
                self.bench.latency_test_run_once(1024, profile=True, profile_stage="decode")
            self.assertIs(self.kernel.decode_attention_fwd, decorated)

        self.assertEqual(self.sampler_calls, [(step, 0) for step in range(1023)])
        self.assertEqual(self.samples, [(2**exponent - 1, 0) for exponent in range(10)])
        self.assertEqual(sum(call[0] == "decode" for call in self.kernel_calls), (31 + 1023) * 10)
        self.assertEqual(len(list(self.root.glob("decode-*/inputs/decode_attention_fwd-*.pt"))), 10)
        self.assertFalse((self.root / "inputs").exists())
        self.assertIn("selected 10 decode calls and wrote 10 distinct inputs", output.getvalue())
        self.assert_hooks_restored()

    def test_dump_outside_the_measured_forward_stays_in_the_root(self):
        outside = self.dump_inputs(self.decode_attention_fwd)
        with self.capturing("decode", output_len=5) as output:
            self.layer = (-1, 0)
            outside(self.q, self.kv, self.kv, FakeIndptr([0, 1, 2]))
            self.bench.latency_test_run_once(5, profile=True, profile_stage="decode")

        outside_capture, = self.root.glob("inputs/decode_attention_fwd-*.pt")
        self.assertEqual(outside_capture.read_bytes(), b"test-only input data")
        self.assertEqual(len(list(self.root.glob("decode-*/inputs/decode_attention_fwd-*.pt"))), 3)
        self.assertIn("selected 3 decode calls and wrote 3 distinct inputs", output.getvalue())
        self.assertNotIn(f"Captured TritonX input dump {outside_capture}", output.getvalue())
        self.assert_hooks_restored()

    def test_rejects_sampler_that_ignores_power_of_two_keyword(self):
        def dump_every_call(function, *, sampling="all"):
            self.assertEqual(sampling, "power_of_2")
            return self.dump_inputs(function)

        with self.assertRaisesRegex(capture_decode.CaptureError, "more than 3 selected"):
            with self.capturing("decode", output_len=5, dump_inputs=dump_every_call):
                self.bench.latency_test_run_once(5, profile=True, profile_stage="decode")
        self.assert_hooks_restored()

    def test_resolves_a_custom_callable(self):
        self.custom_target = True
        with self.capturing("decode", output_len=3, targets=[target("pkg.custom:custom_attention")]) as output:
            self.bench.latency_test_run_once(3, profile=True, profile_stage="decode")

        self.assertEqual(self.kernel_imports, ["pkg.custom"])
        self.assertEqual(self.samples, [(step, layer) for step in range(2) for layer in range(10)])
        self.assertEqual(len(list(self.root.glob("decode-*/inputs/custom_attention-*.pt"))), 20)
        self.assertIn("x shape (2, 4, 8) dtype bf16", output.getvalue())
        self.assert_hooks_restored()

    def test_targets_with_same_function_name_capture_independently(self):
        def named_launcher(label):
            def launch(x):
                self.kernel_calls.append((label, *self.layer))
                return x

            return launch

        gate = named_launcher("gate")
        down = named_launcher("down")
        self.modules = {"pkg.gate": SimpleNamespace(launch=gate), "pkg.down": SimpleNamespace(launch=down)}
        self.extra_targets = list(self.modules.values())
        targets = [target("pkg.gate:launch", "power_of_2"), target("pkg.down:launch")]
        with self.capturing("decode", output_len=5, targets=targets):
            self.bench.latency_test_run_once(2, profile=False, profile_stage="all")
            self.bench.latency_test_run_once(5, profile=True, profile_stage="decode")

        self.assertEqual([layer for operation, layer in self.samples_by_function if operation is gate], [(0, 0), (1, 0), (3, 0)])
        self.assertEqual([layer for operation, layer in self.samples_by_function if operation is down],
                         [(step, layer) for step in range(4) for layer in range(10)])
        run_dir, = self.root.glob("decode-*")
        self.assertEqual(len(list(run_dir.glob("1-launch/inputs/launch-*.pt"))), 3)
        self.assertEqual(len(list(run_dir.glob("2-launch/inputs/launch-*.pt"))), 40)
        self.assertFalse((run_dir / "inputs").exists())
        self.assertIs(self.modules["pkg.gate"].launch, gate)
        self.assertIs(self.modules["pkg.down"].launch, down)
        self.assert_hooks_restored()

    def test_empty_targets_do_not_install_or_import_capture(self):
        with patch.object(capture_decode, "load_dump_inputs", side_effect=AssertionError("unexpected import")):
            with capture_decode.install_capture(None, "decode", [], []):
                pass

    def test_only_power_of_two_requires_the_sampling_keyword(self):
        def legacy_dump_inputs(function):
            return self.dump_inputs(function)

        with self.capturing("prefill", output_len=1, dump_inputs=legacy_dump_inputs):
            self.bench.latency_test_run_once(1, profile=True, profile_stage="prefill")
        self.assertEqual(len(self.samples), 20)
        with self.assertRaisesRegex(capture_decode.CaptureError, "sampling='power_of_2'"):
            with self.capturing("decode", dump_inputs=legacy_dump_inputs):
                self.fail("Power-of-two capture was enabled on an older TritonX.")
        self.assert_hooks_restored()

    def test_rejects_wrong_sampled_geometry_and_restores_hooks(self):
        self.decode_mismatch = 1
        with self.assertRaisesRegex(capture_decode.CaptureError, "Expected live KV length 4097"):
            with self.capturing("decode"):
                self.bench.latency_test_run_once(2, profile=True, profile_stage="decode")
        self.assertEqual(self.sampler_calls, [])
        self.assert_hooks_restored()

        self.prefill_mismatch = 1
        with self.assertRaisesRegex(capture_decode.CaptureError, "does not match query offsets"):
            with self.capturing("prefill"):
                self.bench.latency_test_run_once(2, profile=True, profile_stage="prefill")
        self.assertEqual(self.sampler_calls, [])
        self.assert_hooks_restored()

    def test_rejects_missing_target_and_empty_dump(self):
        self.missing_decode_target = True
        with self.assertRaisesRegex(capture_decode.CaptureError, "was not called in measured decode step 0"):
            with self.capturing("decode"):
                self.bench.latency_test_run_once(2, profile=True, profile_stage="decode")
        self.assert_hooks_restored()

        self.missing_decode_target = False
        self.empty_output = True
        with self.assertRaisesRegex(capture_decode.CaptureError, "No complete set of TritonX"):
            with self.capturing("decode"):
                self.bench.latency_test_run_once(2, profile=True, profile_stage="decode")
        self.assert_hooks_restored()

    def test_restores_triton_jit_after_import(self):
        original_jit = object()
        triton = SimpleNamespace(jit=original_jit)

        def imports(name):
            if name == "triton":
                return triton
            triton.jit = object()
            return SimpleNamespace(dump_inputs=self.dump_inputs)

        with patch.object(capture_decode, "import_module", side_effect=imports):
            self.assertEqual(capture_decode.load_dump_inputs(), self.dump_inputs)
        self.assertIs(triton.jit, original_jit)


if __name__ == "__main__":
    unittest.main()
