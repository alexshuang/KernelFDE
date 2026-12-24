import pickle
import sys
import tempfile
import unittest
import zipfile
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


SKILL = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op"
with patch.object(sys, "path", [str(SKILL / "assets/profiling"), str(SKILL / "scripts"), *sys.path]):
    import capture_case


class CaptureCaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "inputs"
        self.events = []
        self.files = ["op-0123456789ab.pt"]
        self.payload = {"func_name": "op", "inputs": {"tokens": 128, "scale": 1}}
        self.tune = SimpleNamespace(op=self.op)
        self.bench = SimpleNamespace(CASES={"small": 32, "chosen": 128},
                                     make_inputs=Mock(side_effect=lambda n: {"tokens": n}))
        self.tritonx = SimpleNamespace(dump_inputs=self.dump_inputs, replay_inputs=Mock())
        cuda = SimpleNamespace(is_available=lambda: True, synchronize=lambda: self.events.append("sync"))
        self.torch = SimpleNamespace(Tensor=type("Tensor", (), {}), cuda=cuda)

    def op(self, tokens, *, scale=1):
        self.events.append((tokens, scale))

    def dump_inputs(self, target, *, compress_all):
        self.assertEqual(target, self.op)
        self.assertFalse(compress_all)

        def dump(*args, **kwargs):
            self.directory.mkdir(exist_ok=True)
            for name in self.files:
                with zipfile.ZipFile(self.directory / name, "w") as archive:
                    archive.writestr("archive/data.pkl", pickle.dumps(self.payload))
            return target(*args, **kwargs)

        return dump

    def invoke(self, *, verify=False):
        modules = {"tune_demo": self.tune, "bench_demo": self.bench, "torch": self.torch, "tritonx": self.tritonx}
        environment = SimpleNamespace(environ={"TRITON_DUMP_DIR": str(self.root)})
        with (patch.dict(sys.modules, modules), patch.object(capture_case, "os", environment),
              patch.object(sys, "path", sys.path.copy())):
            capture_case.run(str(self.root), "demo", "op", "chosen", verify_replay=verify)

    def test_calls_once_and_replay_does_not_rebuild_inputs(self):
        self.invoke()
        self.assertEqual(self.events, [(128, 1), "sync"])
        self.tritonx.replay_inputs.return_value.replay_all.side_effect = lambda: self.events.append("replay")
        self.invoke(verify=True)
        self.assertEqual(self.events, [(128, 1), "sync", "replay", "sync"])
        self.tritonx.replay_inputs.assert_called_once_with(self.op)
        self.bench.make_inputs.assert_called_once_with(128)
        with self.assertRaisesRegex(ValueError, "existing input PTs"):
            self.invoke()

    def test_prefers_adapter_and_bypasses_existing_dump(self):
        @wraps(self.op)
        def decorated(*args, **kwargs):
            self.fail("Existing dump wrapper must not run")

        decorated.__decorator_name__ = "dump_inputs"
        self.tune.op = decorated
        self.bench.profile_inputs = lambda n: ((n,), {"scale": 3})
        self.payload["inputs"]["scale"] = 3
        self.invoke()
        self.bench.make_inputs.assert_not_called()
        self.assertEqual(self.events, [(128, 3), "sync"])

    def test_rejects_unusable_calls_before_capture(self):
        self.bench.make_inputs = lambda n: (n, {})
        with self.assertRaisesRegex(TypeError, "kwargs dict"):
            self.invoke()
        self.bench.make_inputs = lambda n: ((n,), {})
        self.tune.op = lambda tokens, /: None
        with self.assertRaisesRegex(TypeError, "keyword-compatible"):
            self.invoke()
        self.assertFalse(self.directory.exists())

    def test_requires_one_matching_file(self):
        for files in ([], ["other-a.pt"], ["op-a.pt", "op-b.pt"]):
            with self.subTest(files=files), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                self.directory = self.root / "inputs"
                self.files = files
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    self.invoke()

    def test_rejects_wrong_entry_and_wrong_case(self):
        self.payload["func_name"] = "other"
        with self.assertRaisesRegex(ValueError, "records 'other'"):
            self.invoke()
        (self.directory / self.files[0]).unlink()
        self.payload["func_name"] = "op"
        self.payload["inputs"]["tokens"] = 32
        with self.assertRaisesRegex(ValueError, "op.tokens"):
            self.invoke()

    def test_replay_must_preserve_nested_tensor_layout_and_scalar_types(self):
        tensor = self.torch.Tensor()
        tensor.shape, tensor.dtype, tensor.stride = (3, 2), "torch.float16", lambda: (2, 1)
        metadata = {"kind": "tensor", "shape": [3, 2], "dtype": "float16", "stride": [2, 1], "seed": 5}
        capture_case._check_input("kv", (tensor,), [metadata], self.torch)
        tensor.stride = lambda: (1, 3)
        with self.assertRaisesRegex(ValueError, r"stride of kv\[0\]"):
            capture_case._check_input("kv", (tensor,), [metadata], self.torch)
        with self.assertRaisesRegex(ValueError, "string argument"):
            capture_case._check_input("layout", "hnd", "hnd", self.torch)


if __name__ == "__main__":
    unittest.main()
