from io import BytesIO
import json
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import unittest
import warnings
from zipfile import ZipFile, ZipInfo


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/kernel-optimize/scripts"))
from round_input import input_kind, open_round_input, workspace


def add_tar_file(archive, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, BytesIO(data))


class RoundInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "input.zip"

    def test_explicit_descriptor_takes_priority_over_legacy_layout(self):
        (self.root / "candidates").mkdir()
        (self.root / "run_round.py").write_bytes(b"")
        descriptor = self.root / "round.json"
        with open_round_input(self.root) as extracted:
            self.assertEqual(extracted, self.root)
            self.assertEqual(input_kind(extracted), "candidates")
            for phase in ("initial", "candidates", "final"):
                descriptor.write_text(json.dumps({"schema_version": 1, "phase": phase}), encoding="utf-8")
                self.assertEqual(input_kind(extracted), phase)
            for descriptor_data in ({"phase": "final"}, {"schema_version": True, "phase": "final"},
                                    {"schema_version": 1, "phase": "invalid"}, {"candidates": []}):
                descriptor.write_text(json.dumps(descriptor_data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "round descriptor"):
                    input_kind(extracted)

    def test_flat_sealed_and_wrapped_legacy_zip(self):
        for prefix, marker in (("", "profile-manifest.json"), ("one-root/", "prof.sh")):
            with self.subTest(prefix=prefix):
                with ZipFile(self.path, "w") as archive:
                    archive.writestr(prefix + marker, b"input marker")
                    archive.writestr(prefix + "inputs/sample.pt", b"recorded")
                with open_round_input(self.path, temp_parent=self.root) as extracted:
                    self.assertEqual(input_kind(extracted), "initial")
                    self.assertEqual((extracted / "inputs/sample.pt").read_bytes(), b"recorded")
                    if prefix:
                        self.assertEqual(extracted.name, "one-root")
                self.assertFalse(extracted.exists())

    def test_rejects_traversal_reserved_paths_and_collisions(self):
        for names in (("../escaped",), ("/rooted",), ("D:/drive",), ("dir\\escape",),
                      ("nested/CON .csv",), ("nested/./dot",), ("same/a", "same/a"),
                      ("Nested/a", "nested/b"), ("collision", "collision/file"),
                      ("nested/caf\u00e9", "nested/cafe\u0301"), ("one/a", "two/a")):
            with self.subTest(names=names):
                with ZipFile(self.path, "w") as archive, warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    for name in names:
                        member = ZipInfo(name)
                        member.filename = name
                        archive.writestr(member, b"unsafe")
                with self.assertRaises(ValueError), open_round_input(self.path, temp_parent=self.root):
                    self.fail("unsafe ZIP was extracted")
                self.assertEqual(list(self.root.iterdir()), [self.path])

    def _shared_cases(self):
        round_root = self.root / "round"
        baseline = round_root / "baseline"
        (baseline / "inputs").mkdir(parents=True, exist_ok=True)
        (baseline / "inputs/sample.pt").write_bytes(b"recorded")
        (baseline / "operator.py").write_bytes(b"def operator(): pass\n")
        if not (baseline / workspace.MANIFEST).exists():
            workspace.seal(baseline, operator="example", entry="operator", pt="inputs/sample.pt",
                           code=["operator.py"], runtime=[])
        candidate = round_root / "candidates" / "option"
        if not candidate.exists():
            workspace.clone(baseline, candidate, proposal="example/0001", comparison_run="same-round",
                            shared_input=True)
        return round_root, baseline, candidate

    def _write_shared_zip(self, symlink_name, target, *, change_baseline=False):
        round_root, baseline, candidate = self._shared_cases()
        info = ZipInfo(f"round/{symlink_name}")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with ZipFile(self.path, "w") as archive:
            archive.writestr("round/run_round.py", b"")
            for case in (baseline, candidate):
                for filename in ("operator.py", workspace.MANIFEST):
                    archive.write(case / filename, f"round/{case.relative_to(round_root).as_posix()}/{filename}")
            archive.writestr("round/baseline/inputs/sample.pt", b"tampered" if change_baseline else b"recorded")
            archive.writestr(info, target)

    def _write_shared_tar(self, symlink_name, target, *, change_baseline=False):
        round_root, baseline, candidate = self._shared_cases()
        self.path = self.root / "input.tar.gz"
        info = tarfile.TarInfo(f"round/{symlink_name}")
        info.type = tarfile.SYMTYPE
        info.linkname = target
        with tarfile.open(self.path, "w:gz") as archive:
            add_tar_file(archive, "round/run_round.py", b"")
            for case in (baseline, candidate):
                for filename in ("operator.py", workspace.MANIFEST):
                    add_tar_file(archive, f"round/{case.relative_to(round_root).as_posix()}/{filename}",
                                 (case / filename).read_bytes())
            add_tar_file(archive, "round/baseline/inputs/sample.pt", b"tampered" if change_baseline else b"recorded")
            archive.addfile(info)

    def test_verified_candidate_link_is_portable_and_readable(self):
        target = "../../../baseline/inputs/sample.pt"
        self._write_shared_zip("candidates/option/inputs/sample.pt", target)
        with open_round_input(self.path) as extracted:
            self.assertEqual(input_kind(extracted), "candidates")
            case = extracted / "candidates/option"
            self.assertEqual((case / "inputs/sample.pt").read_bytes(), target.encode())
            self.assertTrue(workspace.load_verified(case)["shared_input"])

    def test_rejects_unrelated_or_unverified_candidate_links(self):
        name = "candidates/option/inputs/sample.pt"
        target = "../../../baseline/inputs/sample.pt"
        for member, link, tamper, error in (
            ("outside", target, False, "Unexpected ZIP symlink"),
            (name, "../../../outside/sample.pt", False, "Unexpected ZIP symlink"),
            (name, target, True, "Required file SHA-256 mismatch"),
        ):
            with self.subTest(member=member, link=link, tamper=tamper):
                self._write_shared_zip(member, link, change_baseline=tamper)
                with self.assertRaisesRegex(ValueError, error), open_round_input(self.path):
                    self.fail("unsafe ZIP link was extracted")

    def test_invalid_archive_is_reported_as_input_error(self):
        self.path.write_bytes(b"bad ZIP")
        with self.assertRaisesRegex(ValueError, "Cannot read round ZIP"), open_round_input(self.path):
            self.fail("invalid ZIP was accepted")

    def test_tar_verifies_shared_links_and_rejects_an_unverified_target(self):
        name = "candidates/option/inputs/sample.pt"
        target = "../../../baseline/inputs/sample.pt"
        self._write_shared_tar(name, target)
        with open_round_input(self.path, temp_parent=self.root) as extracted:
            self.assertEqual(input_kind(extracted), "candidates")
            case = extracted / "candidates/option"
            marker = case / "inputs/sample.pt"
            self.assertFalse(marker.is_symlink())
            self.assertEqual(marker.read_bytes(), target.encode())
            self.assertTrue(workspace.load_verified(case)["shared_input"])
        self.assertFalse(extracted.exists())
        for member, link, tamper, error in (
            ("outside", target, False, "Unexpected TAR.GZ symlink"),
            (name, "../../../outside/sample.pt", False, "Unexpected TAR.GZ symlink"),
            (name, target, True, "Required file SHA-256 mismatch"),
        ):
            with self.subTest(member=member, link=link, tamper=tamper):
                self._write_shared_tar(member, link, change_baseline=tamper)
                with self.assertRaisesRegex(ValueError, error), open_round_input(self.path):
                    self.fail("unsafe TAR.GZ link was extracted")

    def test_tar_rejects_bad_paths_collisions_and_special_members(self):
        self.path = self.root / "input.tar.gz"
        for names in (("../escaped",), ("/rooted",), ("D:/drive",), ("dir\\escape",),
                      ("nested/CON .csv",), ("nested/./dot",), ("same/a", "same/a"),
                      ("Nested/a", "nested/b"), ("collision", "collision/file"),
                      ("nested/caf\u00e9", "nested/cafe\u0301"), ("one/a", "two/a")):
            with self.subTest(names=names):
                with tarfile.open(self.path, "w:gz") as archive:
                    for name in names:
                        add_tar_file(archive, name, b"unsafe")
                with self.assertRaises(ValueError), open_round_input(self.path, temp_parent=self.root):
                    self.fail("unsafe TAR.GZ was extracted")
                self.assertEqual(list(self.root.iterdir()), [self.path])
        for special_type in (tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE):
            with self.subTest(special_type=special_type):
                with tarfile.open(self.path, "w:gz") as archive:
                    member = tarfile.TarInfo("unexpected")
                    member.type = special_type
                    member.linkname = "baseline/inputs/sample.pt" if member.islnk() else ""
                    archive.addfile(member)
                with self.assertRaisesRegex(ValueError, "Unexpected TAR.GZ member type"), open_round_input(self.path):
                    self.fail("special TAR.GZ member was extracted")

    def test_invalid_tar_is_reported_as_input_error(self):
        self.path = self.root / "input.tar.gz"
        self.path.write_bytes(b"bad tar archive")
        with self.assertRaisesRegex(ValueError, "Cannot read round TAR.GZ"), open_round_input(self.path):
            self.fail("invalid TAR.GZ was accepted")


if __name__ == "__main__":
    unittest.main()
