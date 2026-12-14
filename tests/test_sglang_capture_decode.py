import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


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


class DecodeCaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.artifact = Path(temporary.name) / "decode_attention_fwd-fixture.pt"
        self.calls = []
        self.bench = SimpleNamespace(start_profile=self.start_profile, stop_profile=self.stop_profile)
        self.kernel = SimpleNamespace(decode_attention_fwd=self.decode)
        self.original_hooks = (self.bench.start_profile, self.bench.stop_profile, self.kernel.decode_attention_fwd)
        self.q = SimpleNamespace(shape=(2, 4, 8), dtype="bf16", stride=lambda: (32, 8, 1))
        self.kv = SimpleNamespace(shape=(1, 4, 8), dtype="fp8", stride=lambda: (32, 8, 1))

    def start_profile(self):
        self.calls.append("start")

    def stop_profile(self):
        self.calls.append("stop")

    def decode(self, q, k_buffer, v_buffer, kv_indptr):
        self.calls.append("decode")
        return "result"

    def dump_inputs(self, decode, *, compress_all):
        self.assertFalse(compress_all)

        def dump(*args, **kwargs):
            self.calls.append("dump")
            self.artifact.write_bytes(b"recorded inputs")
            return decode(*args, **kwargs)

        return dump

    def capture(self, cli_main):
        with contextlib.redirect_stdout(io.StringIO()):
            return capture_decode.capture(cli_main, self.bench, self.kernel, self.dump_inputs,
                                          self.artifact.parent, batch=2, step=2, expected_kv=7)

    def assert_hooks_restored(self):
        current = (self.bench.start_profile, self.bench.stop_profile, self.kernel.decode_attention_fwd)
        for hook, original in zip(current, self.original_hooks):
            self.assertIs(hook, original)

    def test_captures_only_the_first_decode_in_the_profile_window(self):
        def cli_main():
            self.kernel.decode_attention_fwd(self.q, self.kv, self.kv, FakeIndptr([0, 1, 2]))
            self.bench.start_profile()
            result = self.kernel.decode_attention_fwd(self.q, self.kv, self.kv, FakeIndptr([0, 7, 14]))
            self.assertEqual(result, "result")
            self.kernel.decode_attention_fwd(self.q, self.kv, self.kv, FakeIndptr([0, 8, 16]))
            self.bench.stop_profile()
            self.kernel.decode_attention_fwd(self.q, self.kv, self.kv, FakeIndptr([0, 9, 18]))

        self.assertEqual(self.capture(cli_main), self.artifact)
        self.assertEqual(self.calls, ["decode", "start", "dump", "decode", "decode", "stop", "decode"])
        self.assertEqual(self.artifact.read_bytes(), b"recorded inputs")
        self.assert_hooks_restored()

    def test_does_not_dump_when_geometry_differs_and_restores_hooks(self):
        for query, offsets, message in (
            (self.kv, [0, 7, 14], "Expected batch 2"),
            (self.q, [0, 7, 15], "Expected live KV length 7"),
        ):
            with self.subTest(message=message):
                self.calls.clear()

                def cli_main():
                    self.bench.start_profile()
                    self.kernel.decode_attention_fwd(query, self.kv, self.kv, FakeIndptr(offsets))

                with self.assertRaisesRegex(capture_decode.CaptureError, message):
                    self.capture(cli_main)
                self.assertEqual(self.calls, ["start"])
                self.assertFalse(self.artifact.exists())
                self.assert_hooks_restored()


if __name__ == "__main__":
    unittest.main()
