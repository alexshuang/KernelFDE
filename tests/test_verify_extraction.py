import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


CLI = Path(__file__).resolve().parents[1] / "skills/standalone-triton-op/scripts/verify_extraction.py"
SOURCE = """\
@triton.jit
def kernel(x):
    return x + 1


def launch(x):
    return kernel[(1,)](x, num_warps=4)
"""


class VerifyExtractionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source.py"
        self.extracted = self.root / "extracted.py"
        self.diff = self.root / "changes.patch"
        self.source.write_bytes(SOURCE.encode("utf-8"))

    def verify(self, extracted, code, *args):
        self.extracted.write_bytes(extracted.encode("utf-8"))
        result = subprocess.run(
            [sys.executable, "-B", str(CLI), "--source", str(self.source),
             "--extracted", str(self.extracted), "--entry", "kernel", "--diff", str(self.diff), *args],
            capture_output=True, encoding="utf-8", check=False,
        )
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual(Path(report["diff"]), self.diff)
        return report

    def test_preserves_kernel_and_allows_removing_launch_configuration(self):
        report = self.verify(SOURCE.replace(", num_warps=4", ""), 0, "--config-wrapper", "launch")
        self.assertEqual(report["status"], "verified")
        checked = {entry["definition"]: entry for entry in report["checked"]}
        self.assertTrue(checked["kernel"]["source_bytes_identical"])
        self.assertEqual(checked["launch"]["mode"], "configuration_deletions")
        self.assertIn("-    return kernel[(1,)](x, num_warps=4)", self.diff.read_text(encoding="utf-8"))

    def test_requests_review_when_a_comment_changes(self):
        report = self.verify(SOURCE.replace("return x + 1", "return x + 1  # extraction note"), 2)
        self.assertEqual(report["status"], "needs_manual_review")
        self.assertEqual([entry["definition"] for entry in report["manual_review"]], ["kernel"])

    def test_rejects_a_kernel_body_change(self):
        report = self.verify(SOURCE.replace("return x + 1", "return x + 2"), 1)
        self.assertEqual(report["status"], "failed")
        self.assertIn("Body changed without an applicable allowance: kernel", report["errors"])

    def test_checks_the_inference_loader_without_renaming_json_keys(self):
        loader = '_CONFIG_DIR = Path(__file__).resolve().parent / "config"\n'
        exported = 'options = document["config"]\n'
        report = self.verify(SOURCE + loader + exported, 1)
        self.assertIn("configs/", report["errors"][0])
        self.verify(SOURCE + loader.replace('"config"', '"configs"') + exported, 0)
        self.verify(SOURCE + loader + exported, 0, "--diff-only")

    def test_diff_only_emits_a_portable_patch(self):
        report = self.verify(SOURCE.replace("return x + 1", "return x + 2").replace("\n", "\r\n"),
                             0, "--diff-only")
        self.assertEqual(report["status"], "diff_written")
        diff = self.diff.read_bytes()
        self.assertTrue(diff.startswith(b"--- a/source.py\n+++ b/extracted.py\n"))
        self.assertIn(b"-    return x + 1\n+    return x + 2\n", diff)
        self.assertNotIn(b"\r\n", diff)


if __name__ == "__main__":
    unittest.main()
