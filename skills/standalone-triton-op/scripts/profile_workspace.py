"""Create, verify, clone, and record standalone single-PT profiling workspaces."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path


MANIFEST = "profile-manifest.json"
RUN = "profile-run.json"
PATCH = "changes.patch"
SCHEMA_VERSION = 1
IDENTITY_FIELDS = ("operator", "entry", "code_sha256", "pt_sha256", "build_sha256",
                   "build_id", "proposal_id", "comparison_run_id")
WINDOWS_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"} | {
    f"{prefix}{digit}" for prefix in ("com", "lpt") for digit in "123456789¹²³"
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _reject_link(path):
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    if stat.S_ISLNK(info.st_mode) or reparse:
        raise ValueError(f"Symlink or reparse point is not allowed: {path}")
    return info


def _directory(path):
    if not stat.S_ISDIR(_reject_link(path).st_mode):
        raise ValueError(f"Expected a directory: {path}")
    return path


def _parts(relative):
    if not isinstance(relative, str):
        raise ValueError(f"Expected a relative POSIX path: {relative!r}")
    parts = relative.split("/")
    if any(part in {"", ".", ".."} or part.endswith((" ", "."))
           or part.split(".", 1)[0].casefold() in WINDOWS_DEVICES
           or any(char in '<>:"\\|?*' or ord(char) < 32 for char in part)
           for part in parts):
        raise ValueError(f"Invalid portable relative path: {relative!r}")
    return parts


def _required_parts(relative):
    parts = _parts(relative)
    first = parts[0].casefold()
    leaf = parts[-1].casefold()
    if (first in {"output", MANIFEST, RUN, PATCH, ".profile-package.lock"}
            or leaf.endswith((".perf", ".lock", ".tar.gz", ".zip", ".pyc"))
            or any(part.casefold() in {"__pycache__", ".cache"} for part in parts)):
        raise ValueError(f"Generated artifacts cannot be required files: {relative}")
    return parts


def _regular_file(root, relative):
    *parents, leaf = _parts(relative)
    current = _directory(root)
    for part in parents:
        current = _directory(current / part)
    path = current / leaf
    if not stat.S_ISREG(_reject_link(path).st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    return path


def _required_sha256(root, relative):
    path = _regular_file(root, relative)
    if relative == "prof.sh":
        script = path.read_bytes()
        if b"\r\n" in script:
            raise ValueError("prof.sh must use LF line endings for Bash on HCU")
        return _sha256(script)
    return _file_sha256(path)


def _require_string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _require_digest(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _validate_inventory(files, pt_path, *, digests):
    if not isinstance(files, list) or not files:
        raise ValueError("required_files must list runtime files")
    paths = set()
    spellings = {}
    roles = {"code": [], "input_pt": [], "runtime": []}
    for file in files:
        if not isinstance(file, dict) or file.get("role") not in ("code", "input_pt", "runtime"):
            raise ValueError(f"Invalid required file entry: {file!r}")
        relative = file.get("path")
        parts = _required_parts(relative)
        if relative in paths:
            raise ValueError(f"Duplicate required file: {relative}")
        paths.add(relative)
        for end in range(1, len(parts) + 1):
            prefix = "/".join(parts[:end])
            if spellings.setdefault(prefix.casefold(), prefix) != prefix:
                raise ValueError(f"Case-insensitive path collision: {relative}")
        roles[file["role"]].append(relative)
        if digests:
            _require_digest(file.get("sha256"), relative)
    if any(any(parent.as_posix() in paths for parent in Path(path).parents) for path in paths):
        raise ValueError("A required file cannot also be a parent directory")
    if not roles["code"] or roles["input_pt"] != [pt_path] or not pt_path.lower().endswith(".pt"):
        raise ValueError("List at least one code file and exactly one selected input_pt ending in .pt")
    if any(path.lower().endswith(".pt") for path in roles["code"] + roles["runtime"]):
        raise ValueError("Only the selected PT can enter a single-PT workspace")


def _fingerprints(files):
    code = sorted([file["path"], file["sha256"]] for file in files if file["role"] == "code")
    pt = next(file["sha256"] for file in files if file["role"] == "input_pt")
    code_digest = _sha256(json.dumps(code, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    build_digest = _sha256(bytes.fromhex(code_digest) + bytes.fromhex(pt))
    return {"code_sha256": code_digest, "pt_sha256": pt, "build_sha256": build_digest,
            "build_id": build_digest[:12]}


def _validate_identity(manifest):
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != SCHEMA_VERSION):
        raise ValueError("Unsupported profile manifest schema")
    for field in ("operator", "entry"):
        _require_string(manifest.get(field), field)
    for field in ("proposal_id", "comparison_run_id"):
        if field not in manifest:
            raise ValueError(f"Missing field: {field}")
        if manifest[field] is not None:
            _require_string(manifest[field], field)
    if manifest.get("parent_manifest_sha256") is not None:
        _require_digest(manifest["parent_manifest_sha256"], "parent_manifest_sha256")


def _materialize(root, manifest):
    _validate_identity(manifest)
    files = manifest.get("required_files")
    _validate_inventory(files, manifest.get("pt_path"), digests=False)
    records = []
    for file in sorted(files, key=lambda item: item["path"]):
        path = file["path"]
        records.append({"path": path, "role": file["role"], "sha256": _required_sha256(root, path)})
    return {**manifest, "required_files": records, **_fingerprints(records)}


def _declared(root):
    raw = _regular_file(root, MANIFEST).read_bytes()
    manifest = json.loads(raw)
    _validate_identity(manifest)
    files = manifest.get("required_files")
    _validate_inventory(files, manifest.get("pt_path"), digests=True)
    if any(manifest.get(field) != value for field, value in _fingerprints(files).items()):
        raise ValueError("Manifest fingerprints do not match its file list")
    return manifest, _sha256(raw)


def _verified(root):
    manifest, raw_sha = _declared(root)
    for file in manifest["required_files"]:
        path = file["path"]
        if _required_sha256(root, path) != file["sha256"]:
            raise ValueError(f"Required file SHA-256 mismatch: {path}")
    return manifest, raw_sha


def load_verified(root: Path) -> dict:
    """Read a manifest and verify all listed files against their recorded digests."""
    return _verified(Path(root))[0]


def _publish_file(staged, destination):
    if os.name == "nt":
        # Windows rename is atomic and raises if the destination already exists.
        staged.rename(destination)
    else:
        os.link(staged, destination)


def _write(path, data, *, replace=False):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        if replace:
            staged.replace(path)
        else:
            _publish_file(staged, path)
    finally:
        staged.unlink(missing_ok=True)


@contextmanager
def _exclusive(path):
    with path.open("x", encoding="ascii") as lock:
        lock.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        path.unlink()


def seal(root, *, operator, entry, pt, code, runtime, proposal=None, comparison_run=None):
    """Record an explicit runtime inventory in a new workspace or legacy directory."""
    files = [{"path": path, "role": role} for role, names in (
        ("code", code), ("input_pt", [pt]), ("runtime", runtime)) for path in names]
    manifest = _materialize(root, {"schema_version": SCHEMA_VERSION, "operator": operator,
                                  "entry": entry, "pt_path": pt, "required_files": files,
                                  "proposal_id": proposal, "comparison_run_id": comparison_run})
    _write(root / MANIFEST, _json_bytes(manifest))
    return manifest


def _exists(path):
    return os.path.lexists(path)


def check_build_collision(first, second):
    if first["build_id"] == second["build_id"] and first["build_sha256"] != second["build_sha256"]:
        raise ValueError(f"Build ID prefix collision: {first['build_id']}")


def clone(base, destination, *, proposal, comparison_run):
    manifest, parent_sha = _verified(base)
    _require_string(proposal, "proposal_id")
    _require_string(comparison_run, "comparison_run_id")
    base = base.resolve()
    destination = destination.absolute()
    resolved_destination = destination.resolve()
    if base in (resolved_destination, *resolved_destination.parents):
        raise ValueError("Candidate directory must be outside the baseline")
    destination.parent.mkdir(parents=True, exist_ok=True)
    candidate = {**manifest, "proposal_id": proposal, "comparison_run_id": comparison_run,
                 "parent_manifest_sha256": parent_sha}
    lock = destination.with_name(f".{destination.name}.clone.lock")
    with _exclusive(lock):
        if _exists(destination):
            raise FileExistsError(f"Candidate directory already exists: {destination}")
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".candidate-") as staging:
            staged = Path(staging) / "workspace"
            staged.mkdir()
            for file in manifest["required_files"]:
                relative = file["path"]
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(_regular_file(base, relative), target)
            _write(staged / MANIFEST, _json_bytes(candidate))
            load_verified(staged)
            if _exists(destination):
                raise FileExistsError(f"Candidate directory already exists: {destination}")
            staged.rename(destination)
    return candidate


def _diff(base, root, previous, actual):
    before = {file["path"]: file for file in previous["required_files"]}
    sections = []
    for file in actual["required_files"]:
        path = file["path"]
        if file["sha256"] == before[path]["sha256"]:
            continue
        old = _regular_file(base, path).read_bytes()
        new = _regular_file(root, path).read_bytes()
        if _sha256(old) != before[path]["sha256"] or _sha256(new) != file["sha256"]:
            raise ValueError(f"Required file changed while generating the patch: {path}")
        if b"\x00" in old or b"\x00" in new:
            raise ValueError(f"A textual patch cannot represent changed binary data: {path}")
        diff = difflib.diff_bytes(difflib.unified_diff, old.splitlines(keepends=True),
                                  new.splitlines(keepends=True), f"a/{path}\t".encode("utf-8"),
                                  f"b/{path}\t".encode("utf-8"))
        sections.extend(line if line.endswith(b"\n") else line + b"\n\\ No newline at end of file\n"
                        for line in diff)
    return b"".join(sections)


def _zip_info(path, mode=0o644):
    info = zipfile.ZipInfo(path)
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def _build_zip(target, root, manifest, manifest_bytes, patch):
    with zipfile.ZipFile(target, "w") as archive:
        for file in manifest["required_files"]:
            relative = file["path"]
            path = _regular_file(root, relative)
            executable = relative.endswith(".sh") or bool(path.stat().st_mode & stat.S_IXUSR)
            mode = 0o755 if executable else 0o644
            digest = hashlib.sha256()
            with path.open("rb") as stream, archive.open(_zip_info(relative, mode), "w", force_zip64=True) as output:
                for data in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(data)
                    output.write(data)
            if digest.hexdigest() != file["sha256"]:
                raise ValueError(f"Required file changed during packaging: {relative}")
        archive.writestr(_zip_info(MANIFEST), manifest_bytes)
        archive.writestr(_zip_info(PATCH), patch)


def package(base, root, archive):
    """Refresh an edited candidate, then publish a standalone archive without overwriting one."""
    with _exclusive(_directory(root) / ".profile-package.lock"):
        return _package(base, root, archive)


def _package(base, root, archive):
    previous, parent_sha = _verified(base)
    candidate, _ = _declared(root)
    if candidate.get("parent_manifest_sha256") != parent_sha:
        raise ValueError("Candidate does not belong to the supplied baseline manifest")
    _require_string(candidate["proposal_id"], "proposal_id")
    _require_string(candidate["comparison_run_id"], "comparison_run_id")
    for key in ("operator", "entry", "pt_path"):
        if candidate[key] != previous[key]:
            raise ValueError(f"Candidate changed baseline {key}")
    if {(file["path"], file["role"]) for file in candidate["required_files"]} != {
            (file["path"], file["role"]) for file in previous["required_files"]}:
        raise ValueError("Candidate runtime inventory differs from the baseline")
    if _exists(archive):
        raise FileExistsError(f"Candidate archive already exists: {archive}")
    for directory in (base.resolve(), root.resolve()):
        if directory in archive.resolve().parents:
            raise ValueError("Place the candidate ZIP outside both profiling workspaces")
    actual = _materialize(root, candidate)
    if actual["pt_sha256"] != previous["pt_sha256"]:
        raise ValueError("Candidate changed the recorded PT")
    check_build_collision(previous, actual)
    check_build_collision(candidate, actual)
    patch = _diff(base, root, previous, actual)
    if not patch:
        raise ValueError("Candidate has no changes to package")
    manifest_bytes = _json_bytes(actual)
    patch_path = root / PATCH
    previous_patch = _regular_file(root, PATCH).read_bytes() if _exists(patch_path) else None
    previous_manifest = _regular_file(root, MANIFEST).read_bytes()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix=".bundle-") as staging:
        staged_zip = Path(staging) / "candidate.zip"
        _build_zip(staged_zip, root, actual, manifest_bytes, patch)
        _write(patch_path, patch, replace=previous_patch is not None)
        try:
            _write(root / MANIFEST, manifest_bytes, replace=True)
            _publish_file(staged_zip, archive)
        except OSError:
            _write(root / MANIFEST, previous_manifest, replace=True)
            if previous_patch is None:
                patch_path.unlink()
            else:
                _write(patch_path, previous_patch, replace=True)
            raise
    return actual


def begin(root):
    _, manifest_sha = _verified(root)
    return {"run_id": uuid.uuid4().hex, "manifest_sha256": manifest_sha}


def _effective_configs(root):
    directory = root / "output" / "configs"
    if not _exists(directory):
        return []
    files = []
    directories = [_directory(directory)]
    while directories:
        for path in directories.pop().iterdir():
            info = _reject_link(path)
            if stat.S_ISDIR(info.st_mode):
                directories.append(path)
            elif path.suffix == ".json" and stat.S_ISREG(info.st_mode):
                files.append({"path": path.relative_to(root).as_posix(), "sha256": _file_sha256(path)})
    return sorted(files, key=lambda file: file["path"])


def finish(root, token, environment):
    manifest, manifest_sha = _verified(root)
    if not isinstance(token, dict) or token.get("manifest_sha256") != manifest_sha:
        raise ValueError("The worktree manifest changed after this run started")
    run_id = token.get("run_id")
    if not isinstance(run_id, str) or len(run_id) != 32 or uuid.UUID(hex=run_id).hex != run_id:
        raise ValueError("Invalid profiling run ID")
    if not isinstance(environment, dict):
        raise ValueError("The environment metadata must be a JSON object")
    output = _directory(root / "output")
    record = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "manifest_sha256": manifest_sha,
              "environment": environment, "effective_configs": _effective_configs(root),
              **{field: manifest[field] for field in IDENTITY_FIELDS}}
    _write(output / RUN, _json_bytes(record))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    seal_parser = commands.add_parser("seal", help="record an explicit runtime inventory")
    for label in ("operator", "entry", "pt"):
        seal_parser.add_argument(f"--{label}", required=True)
    seal_parser.add_argument("--code", action="append", required=True)
    seal_parser.add_argument("--runtime", action="append", default=[])
    seal_parser.add_argument("--proposal")
    seal_parser.add_argument("--comparison-run")
    for name in ("seal", "verify", "begin", "finish"):
        command = seal_parser if name == "seal" else commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "finish":
            command.add_argument("--token", required=True)
            command.add_argument("--environment", type=Path, required=True)
    clone_parser = commands.add_parser("clone", help="copy only required files into a candidate")
    clone_parser.add_argument("base", type=Path)
    clone_parser.add_argument("destination", type=Path)
    clone_parser.add_argument("--proposal", required=True)
    clone_parser.add_argument("--comparison-run", required=True)
    package_parser = commands.add_parser("package", help="refresh a candidate and publish a standalone ZIP")
    package_parser.add_argument("base", type=Path)
    package_parser.add_argument("root", type=Path)
    package_parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "seal":
            result = seal(args.root, operator=args.operator, entry=args.entry, pt=args.pt, code=args.code,
                          runtime=args.runtime, proposal=args.proposal, comparison_run=args.comparison_run)
        elif args.command == "verify":
            result = load_verified(args.root)
        elif args.command == "clone":
            result = clone(args.base, args.destination, proposal=args.proposal, comparison_run=args.comparison_run)
        elif args.command == "package":
            result = package(args.base, args.root, args.zip)
        elif args.command == "begin":
            result = begin(args.root)
        else:
            result = finish(args.root, json.loads(args.token), json.loads(args.environment.read_bytes()))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
