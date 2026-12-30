"""Create, verify, clone, and record standalone single-PT profiling workspaces."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path


MANIFEST = "profile-manifest.json"
RUN = "profile-run.json"
PATCH = "changes.patch"
SAME_ROUND = "same-round"
COMPARISON_RUN_ENV = "KERNELFDE_COMPARISON_RUN_ID"
CONFIG_DIRECTORY = "configs"
LEGACY_CONFIG_DIRECTORY = "config"
LEGACY_FIXED_CONFIG_DIRECTORY = "frozen_configs"
CONFIG_DIRECTORIES = (CONFIG_DIRECTORY, LEGACY_CONFIG_DIRECTORY, LEGACY_FIXED_CONFIG_DIRECTORY)
CONFIG_ROOT = re.compile(r"(?:[A-Za-z_]\w*/)*?(?:" + "|".join(CONFIG_DIRECTORIES) + r")(?=/|$)")
CONFIG_EXPORT = re.compile(r"([a-zA-Z_]\w*)-device=([a-zA-Z0-9_]+)\.json", re.ASCII)
GIT_EXCLUDES = (
    "/inputs/\n/output/\n/output_*.tar.gz\n/.output_*\n/profile-*.json\n/changes.patch\n"
    "/output_*/\n/perf_out/\n/perf_out_*/\n/.triton-cache.*/\n"
    "__pycache__/\n*.py[cod]\n*.lock\n"
)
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
    if (first in {".git", "output", "perf_out", MANIFEST, RUN, PATCH, ".profile-package.lock"}
            or (len(parts) > 1 and first.startswith(("output_", "perf_out_", ".triton-cache.")))
            or leaf.endswith((".perf", ".lock", ".tar.gz", ".zip", ".pyc"))
            or any(part.casefold() in {"__pycache__", ".cache"} for part in parts)):
        raise ValueError(f"Generated artifacts cannot be required files: {relative}")
    return parts


def _file_path(root, relative):
    *parents, leaf = _parts(relative)
    current = _directory(root)
    for part in parents:
        current = _directory(current / part)
    return current / leaf


def _regular_file(root, relative):
    path = _file_path(root, relative)
    if not stat.S_ISREG(_reject_link(path).st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    return path


def _config_root(path):
    # The native loader resolves paths next to its module, including pkg.op.
    match = CONFIG_ROOT.match(path) if path.lower().endswith(".json") else None
    return match.group() if match else None


def config_directory(paths):
    """Find the one configuration root in an inventory, including legacy packages."""
    roots = {name for path in paths if (name := _config_root(path))}
    if len(roots) > 1:
        raise ValueError(f"Conflicting configuration directories: {sorted(roots)}")
    return next(iter(roots), None)


def _check_config_roots(root):
    """Also detect a second set of JSON files omitted from the source inventory."""
    roots = [root / name for name in CONFIG_DIRECTORIES if (root / name).is_dir()]
    if len(roots) > 1:
        config_directory(path.relative_to(root).as_posix()
                         for directory in roots for path in _directory(directory).rglob("*.json") if path.is_file())


def fixed_config_directory(manifest):
    directory = config_directory(file["path"] for file in manifest["required_files"])
    name = manifest.get("fixed_config_dir")
    if name is not None and (not isinstance(name, str) or not CONFIG_ROOT.fullmatch(name)
                             or (directory is not None and name != directory)):
        raise ValueError(f"Invalid copied configuration directory: {name!r}")
    # Unmarked inference JSON can also accompany a tuned profiling recipe.
    return directory if directory == LEGACY_FIXED_CONFIG_DIRECTORY else name


def normalize_config_directory(directory):
    if directory and directory.split("/")[-1] == LEGACY_CONFIG_DIRECTORY:
        return directory.removesuffix(LEGACY_CONFIG_DIRECTORY) + CONFIG_DIRECTORY
    return directory


def normalize_config_path(path: str) -> str:
    directory = _config_root(path)
    if directory:
        return normalize_config_directory(directory) + path[len(directory):]
    return path


def normalize_config_loader(data: bytes) -> bytes:
    """Change only the path literal in the native loader, preserving source formatting."""
    if b"_CONFIG_DIR" not in data:
        return data
    expected = ast.parse(f'Path(__file__).resolve().parent / "{LEGACY_CONFIG_DIRECTORY}"', mode="eval").body
    lines = data.splitlines(keepends=True)
    for node in reversed(ast.parse(data).body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if not isinstance(target, ast.Name) or target.id != "_CONFIG_DIR" or node.value is None:
            continue
        if ast.dump(node.value) != ast.dump(expected):
            continue
        literal = node.value.right
        index = literal.lineno - 1
        # AST columns count UTF-8 bytes, excluding the optional file signature.
        offset = 3 if not index and data.startswith(b"\xef\xbb\xbf") else 0
        start, end = literal.col_offset + offset, literal.end_col_offset + offset
        line = lines[index]
        if literal.end_lineno != literal.lineno or line[start:end] not in (b'"config"', b"'config'"):
            raise ValueError("Expected a plain configuration directory literal in _CONFIG_DIR")
        lines[index] = line[:start + 1] + CONFIG_DIRECTORY.encode("ascii") + line[end - 1:]
    return b"".join(lines)


def _normalize_staged_configs(root, code, runtime):
    """Migrate paths and native loaders only inside an isolated copy."""
    changed = set()
    directory = config_directory(runtime)
    if directory != normalize_config_directory(directory):
        previous = _directory(_file_path(root, directory))
        target = previous.with_name(CONFIG_DIRECTORY)
        if _exists(target) or not previous.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Conflicting configuration directories in {root}")
        for path in snapshot_config_files(previous):
            old = f"{directory}/{path}"
            if old not in runtime:
                raise ValueError(f"Unlisted configuration file: {old}")
            changed.update((old, normalize_config_path(old)))
        previous.rename(target)
    for path in code:
        if path.endswith(".py"):
            file = _regular_file(root, path)
            original = file.read_bytes()
            updated = normalize_config_loader(original)
            if original != updated:
                file.write_bytes(updated)
                changed.add(path)
    return changed


def snapshot_config_files(directory: Path) -> dict[str, bytes]:
    """Copy the exported config JSON tree without interpreting or rewriting it."""
    files = {}
    stack = [_directory(directory)]
    while stack:
        for path in stack.pop().iterdir():
            relative = path.relative_to(directory).as_posix()
            _parts(relative)
            mode = _reject_link(path).st_mode
            if stat.S_ISDIR(mode):
                stack.append(path)
            elif stat.S_ISREG(mode) and path.suffix == ".json":
                files[relative] = path.read_bytes()
            else:
                raise ValueError(f"Expected a configuration JSON export: {path}")
    if not files:
        raise ValueError(f"No configuration exports in {directory}")
    return dict(sorted(files.items()))


def _config_groups(document, path):
    configs = document.get("config") if isinstance(document, dict) else None
    if not isinstance(configs, dict) or not configs:
        raise ValueError(f"Missing HCU config mapping: {path}")
    name = Path(path).name
    match = CONFIG_EXPORT.fullmatch(name)
    if match is not None:
        yield match.groups(), configs
    elif name == "config.json":
        for kernel, devices in configs.items():
            if not isinstance(devices, dict) or not devices:
                raise ValueError(f"Missing device configurations for {kernel} in {path}")
            for device, entries in devices.items():
                if not CONFIG_EXPORT.fullmatch(f"{kernel}-device={device}.json") or not isinstance(entries, dict) or not entries:
                    raise ValueError(f"Invalid configuration for {kernel} on {device} in {path}")
                yield (kernel, device), entries
    else:
        raise ValueError(f"Expected a kernel-device configuration export: {path}")


def _validate_launch_options(configs, path):
    for key, options in configs.items():
        try:
            parsed = ast.literal_eval(key)
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"Invalid HCU configuration key: {key!r}") from error
        if not isinstance(parsed, tuple) or str(parsed) != key:
            raise ValueError(f"Expected a complete HCU tuple key: {key!r}")
        if not isinstance(options, dict) or not options or any(
            not name.isidentifier() or not (value is None or type(value) in (str, bool, int)
                                            or type(value) is float and math.isfinite(value))
            for name, value in options.items()
        ):
            raise ValueError(f"Expected scalar launch options for {path}: {key}")


def read_frozen_configs(directory: Path) -> tuple[dict, str, dict[str, bytes]]:
    """Validate exported winners for a round build and preserve their original paths and bytes."""
    files = snapshot_config_files(directory)
    groups, digests = {}, {}
    for path, raw in files.items():
        name = Path(path).name
        if name.casefold() in digests:
            raise ValueError(f"Duplicate kernel-device configuration export: {path}")
        for identity, configs in _config_groups(json.loads(raw), path):
            _validate_launch_options(configs, path)
            group = groups.setdefault(identity, {})
            if group.keys() & configs.keys():
                raise ValueError(f"Duplicate launch key for {identity[0]} on {identity[1]}: {path}")
            group.update(configs)
        digests[name.casefold()] = [name, _sha256(raw)]
    digest = _sha256(json.dumps(sorted(digests.values()), separators=(",", ":")).encode())
    return groups, digest, files


def _round_pt_link(relative):
    parts = _parts(relative)
    if len(parts) != 2 or parts[0] != "inputs" or not parts[1].endswith(".pt"):
        raise ValueError("A shared PT must be a .pt file directly under inputs/")
    return f"../../../baseline/{relative}"


def _shared_pt_file(root, relative, digest, *, restore=False):
    root = root.absolute()
    link = _round_pt_link(relative)
    if root.parent.name != "candidates":
        raise ValueError("A shared PT workspace must be under the round's candidates/ directory")
    round_root = _directory(root.parent.parent)
    _directory(root.parent)
    path = _file_path(root, relative)
    baseline_pt = _regular_file(round_root / "baseline", relative)
    if _exists(path):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            actual = os.readlink(path)
            if os.name == "nt":
                actual = actual.replace("\\", "/")
            if actual != link:
                raise ValueError(f"Candidate PT link must point to {link}: {path}")
            return baseline_pt
        _regular_file(root, relative)
        if path.samefile(baseline_pt):
            return baseline_pt
        # A ZIP client may emit a text marker, and Python's TAR extractor can copy the PT.
        expected = link.encode("utf-8")
        marker = info.st_size == len(expected) and path.read_bytes() == expected
        if not marker and (info.st_size != baseline_pt.stat().st_size or _file_sha256(path) != digest):
            raise ValueError(f"Candidate PT differs from the baseline link or original PT: {path}")
    if restore:
        staged = path.with_name(f".pt-link-{uuid.uuid4().hex}")
        try:
            try:
                staged.symlink_to(link)
            except OSError as error:
                if os.name != "nt" or getattr(error, "winerror", None) != 1314:
                    raise
                # Windows may disallow symlinks. A same-volume hardlink keeps one PT on disk.
                os.link(baseline_pt, staged)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return baseline_pt


def _required_file(root, manifest, relative):
    if manifest.get("shared_input") and relative == manifest["pt_path"]:
        path = _shared_pt_file(root, relative, manifest["pt_sha256"])
        baseline_manifest = _regular_file(path.parent.parent, MANIFEST)
        if _file_sha256(baseline_manifest) != manifest["parent_manifest_sha256"]:
            raise ValueError("Candidate PT does not belong to the recorded baseline manifest")
        return path
    return _regular_file(root, relative)


def _required_sha256(root, manifest, relative):
    path = _required_file(root, manifest, relative)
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
    if any(path.lower().endswith(".pt") or _parts(path)[0].casefold() == "inputs"
           for path in roles["code"] + roles["runtime"]):
        raise ValueError("Only the selected PT can enter a single-PT workspace")


def _recorded_shapes(path):
    try:
        from inspect_kernel_inputs import read_pt
    except ImportError:
        return None
    if not zipfile.is_zipfile(path):
        return None
    try:
        _, arguments, _ = read_pt(path, metadata_only=True)
    except (ValueError, KeyError, TypeError, EOFError, OSError, pickle.UnpicklingError, zipfile.BadZipFile):
        return None

    def collect(value, parts):
        if isinstance(value, dict):
            if value.get("kind") == "tensor" and "shape" in value:
                yield ".".join(parts), value["shape"]
            else:
                for name, child in value.items():
                    yield from collect(child, (*parts, str(name)))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from collect(child, (*parts, str(index)))

    shapes = list(collect(arguments, ()))
    named = dict(shapes)
    return named if named and len(named) == len(shapes) else None


def _fingerprints(files, input_shapes=None):
    code = sorted([file["path"], file["sha256"]] for file in files if file["role"] == "code")
    pt = next(file["sha256"] for file in files if file["role"] == "input_pt")
    code_digest = _sha256(json.dumps(code, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    build_digest = _sha256(bytes.fromhex(code_digest) + bytes.fromhex(pt))
    result = {"code_sha256": code_digest, "pt_sha256": pt, "build_sha256": build_digest,
              "build_id": build_digest[:12]}
    if input_shapes is not None:
        if not isinstance(input_shapes, dict) or not input_shapes or any(
            not isinstance(name, str) or not name.strip() or not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            for name, shape in input_shapes.items()
        ):
            raise ValueError("Input shapes must map tensor argument names to lists of nonnegative dimensions")
        canonical = json.dumps(input_shapes, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        shape_digest = _sha256(canonical.encode("utf-8"))
        result["input_shape_sha256"] = shape_digest
        result["case_sha256"] = _sha256(bytes.fromhex(code_digest) + bytes.fromhex(shape_digest))
    return result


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
    if "shared_input" in manifest and (manifest["shared_input"] is not True
                                       or manifest["proposal_id"] is None
                                       or manifest.get("parent_manifest_sha256") is None):
        raise ValueError("A shared PT requires a candidate with an explicit parent manifest")


def _materialize(root, manifest):
    _validate_identity(manifest)
    files = manifest.get("required_files")
    _validate_inventory(files, manifest.get("pt_path"), digests=False)
    fixed_config_directory(manifest)
    records = []
    for file in sorted(files, key=lambda item: item["path"]):
        path = file["path"]
        records.append({"path": path, "role": file["role"], "sha256": _required_sha256(root, manifest, path)})
    return {**manifest, "required_files": records, **_fingerprints(records, manifest.get("input_shapes"))}


def _declared(root):
    raw = _regular_file(root, MANIFEST).read_bytes()
    manifest = json.loads(raw)
    _validate_identity(manifest)
    files = manifest.get("required_files")
    _validate_inventory(files, manifest.get("pt_path"), digests=True)
    fixed_config_directory(manifest)
    if any(manifest.get(field) != value for field, value in _fingerprints(files, manifest.get("input_shapes")).items()):
        raise ValueError("Manifest fingerprints do not match its file list")
    if manifest.get("input_shapes") is None and any(field in manifest for field in ("input_shape_sha256", "case_sha256")):
        raise ValueError("Shape fingerprints require named input shapes")
    return manifest, _sha256(raw)


def _verified(root):
    manifest, raw_sha = _declared(root)
    _check_config_roots(root)
    folder = manifest.get("fixed_config_dir")
    if folder and "/" in folder:
        _check_config_roots(_file_path(root, folder).parent)
    for file in manifest["required_files"]:
        path = file["path"]
        if _required_sha256(root, manifest, path) != file["sha256"]:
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
def _stage_archive(destination):
    # On Windows, a file moved out of a private temporary directory can keep its ACL.
    # Create the staged file in the delivery directory so it inherits the delivery ACL.
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".profile-archive-", delete=False) as stream:
        staged = Path(stream.name)
    try:
        yield staged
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


def _git(root, *args, check=True, stdin=None):
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith("GIT_")}
    command = ["git", "-C", str(root.resolve()), "--literal-pathspecs", "-c",
               "core.hooksPath=.git/hooks-disabled", "-c", "core.autocrlf=false",
               "-c", "commit.gpgsign=false"]
    if os.name == "nt":
        command.extend(("-c", "core.longpaths=true"))
    result = subprocess.run([*command, *args], env=env, input=stdin, capture_output=True)
    if check and result.returncode:
        raise ValueError(f"Git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result


def _source_paths(manifest):
    return [file["path"] for file in manifest["required_files"] if file["role"] != "input_pt"]


def _head(root):
    if not _exists(root / ".git"):
        return None
    _directory(root / ".git")
    result = _git(root, "rev-parse", "--verify", "HEAD", check=False)
    return result.stdout.decode("ascii").strip() if result.returncode == 0 else None


def _commit_sources(root, paths, message):
    _git(root, "add", "--force", "--", *paths)
    _git(root, "-c", "user.name=Kernel Profiling", "-c", "user.email=profiling@localhost",
         "-c", "i18n.commitEncoding=UTF-8", "commit", "--quiet", "--cleanup=verbatim", "--file=-",
         "--", *paths, stdin=message.encode("utf-8"))
    return _head(root)


def _set_git_excludes(root):
    info = root / ".git" / "info"
    info.mkdir(exist_ok=True)
    _write(info / "exclude", GIT_EXCLUDES.encode("ascii"), replace=True)


def _git_paths(root, *args):
    names = _git(root, *args).stdout.decode("utf-8").split("\0")
    return set(filter(None, names))


def _git_inventory(root, head, paths, label):
    tracked = _git_paths(root, "ls-tree", "-r", "--name-only", "-z", head)
    if not set(paths) <= tracked <= {*paths, ".gitignore"}:
        raise ValueError(f"Git {label} must track the profiling sources and scripts from the manifest")
    if _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=no").stdout:
        raise ValueError(f"Git {label} must have a clean tracked worktree and index")


def _git_baseline(root, manifest):
    paths = _source_paths(manifest)
    head = _head(root)
    if head is None:
        _git(root, "init", "--quiet", "--template=")
        _git(root, "config", "--local", "core.autocrlf", "false")
        _set_git_excludes(root)
        return _commit_sources(root, paths, "Initial profiling sources")

    if manifest.get("git_commit", head) != head:
        raise ValueError("The Git baseline HEAD does not match the manifest commit")
    _git_inventory(root, head, paths, "baseline")
    return head


def seal(root, *, operator, entry, pt, code, runtime, proposal=None, comparison_run=None, input_shapes=None,
         fixed_config_dir=None):
    """Record an explicit runtime inventory in a new workspace or legacy directory."""
    files = [{"path": path, "role": role} for role, names in (
        ("code", code), ("input_pt", [pt]), ("runtime", runtime)) for path in names]
    inventory = {"schema_version": SCHEMA_VERSION, "operator": operator, "entry": entry,
                 "pt_path": pt, "required_files": files, "proposal_id": proposal,
                 "comparison_run_id": comparison_run}
    if fixed_config_dir is not None:
        inventory["fixed_config_dir"] = fixed_config_dir
    if _exists(root / MANIFEST):
        raise FileExistsError(root / MANIFEST)
    detected_shapes = _recorded_shapes(_regular_file(root, pt))
    if input_shapes is not None and detected_shapes is not None and input_shapes != detected_shapes:
        raise ValueError("Supplied input shapes differ from the recorded PT metadata")
    shapes = input_shapes if input_shapes is not None else detected_shapes
    if shapes is not None:
        inventory["input_shapes"] = shapes
    manifest = _materialize(root, inventory)
    _git_baseline(root, manifest)
    _write(root / MANIFEST, _json_bytes(manifest))
    return manifest


def _exists(path):
    return os.path.lexists(path)


def check_build_collision(first, second):
    if first["build_id"] == second["build_id"] and first["build_sha256"] != second["build_sha256"]:
        raise ValueError(f"Build ID prefix collision: {first['build_id']}")


@contextmanager
def _stage_candidate(parent):
    parent = parent.resolve()
    staging = parent / f".candidate-{uuid.uuid4().hex[:12]}"
    # The workspace inside this directory must inherit permissions from the final parent.
    staging.mkdir()
    try:
        yield staging
    finally:
        _directory(staging)
        if staging.resolve().parent != parent:
            raise ValueError(f"Candidate staging directory moved outside its parent: {staging}")

        def retry_readonly(function, filename, error):
            path = Path(filename)
            if os.name != "nt" or not isinstance(error[1], PermissionError) or not path.resolve().is_relative_to(staging):
                raise error[1]
            # Git writes new packfiles and loose objects with the read-only attribute.
            path.chmod(_reject_link(path).st_mode | stat.S_IWRITE)
            function(filename)

        shutil.rmtree(staging, onerror=retry_readonly)


def _copy_workspace(base, destination, manifest, manifest_bytes, commit, *, shared_input=False):
    base = base.resolve()
    destination = destination.absolute()
    resolved_destination = destination.resolve()
    if base in (resolved_destination, *resolved_destination.parents):
        raise ValueError("Destination directory must be outside the source workspace")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f".{destination.name}.clone.lock")
    with _exclusive(lock):
        if _exists(destination):
            raise FileExistsError(f"Workspace directory already exists: {destination}")
        with _stage_candidate(destination.parent) as staging:
            staged = staging / "workspace"
            staged.mkdir()
            bundle = staging / "baseline.bundle"
            _git(base, "bundle", "create", str(bundle), "HEAD")
            _git(staged, "init", "--quiet", "--template=")
            _git(staged, "bundle", "unbundle", str(bundle))
            _git(staged, "config", "--local", "core.autocrlf", "false")
            _git(staged, "reset", "--mixed", "--quiet", commit)
            _set_git_excludes(staged)
            gitignore = _git(staged, "show", f"{commit}:.gitignore", check=False)
            if gitignore.returncode == 0:
                _write(staged / ".gitignore", gitignore.stdout)
            for file in manifest["required_files"]:
                relative = file["path"]
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not (shared_input and file["role"] == "input_pt"):
                    shutil.copy2(_required_file(base, manifest, relative), target)
            _write(staged / MANIFEST, manifest_bytes)
            if not shared_input:
                load_verified(staged)
            if _exists(destination):
                raise FileExistsError(f"Workspace directory already exists: {destination}")
            staged.rename(destination)
            if shared_input:
                try:
                    # The final relative target exists only at the round candidate's depth.
                    _shared_pt_file(destination, manifest["pt_path"], manifest["pt_sha256"], restore=True)
                    load_verified(destination)
                except (OSError, ValueError):
                    destination.rename(staged)
                    raise


def copy_baseline(base, destination, *, standalone=False):
    """Copy a sealed baseline's manifest, runtime inputs, and independent Git history."""
    source, digest = _verified(base)
    if _head(base) is None:
        raise ValueError("The source profiling workspace must have a sealed Git baseline")
    manifest_bytes = _regular_file(base, MANIFEST).read_bytes()
    if _sha256(manifest_bytes) != digest:
        raise ValueError("The baseline manifest changed while preparing the round")
    manifest = dict(source)
    manifest.pop("shared_input", None)
    if standalone:
        manifest.update(proposal_id=None, comparison_run_id=None)
        manifest.pop("parent_git_commit", None)
        manifest.pop("parent_manifest_sha256", None)
    if manifest != source:
        manifest_bytes = _json_bytes(manifest)
    _copy_workspace(base, destination, source, manifest_bytes, _git_baseline(base, source))
    return manifest


def migrate_config_layout(root: Path, manifest: dict) -> dict:
    """Upgrade a freshly copied baseline, recording the migration on top of its measured HEAD."""
    if load_verified(root) != manifest:
        raise ValueError("The staged baseline does not match the supplied manifest")
    _git_baseline(root, manifest)
    code = [file["path"] for file in manifest["required_files"] if file["role"] == "code"]
    runtime = [file["path"] for file in manifest["required_files"] if file["role"] == "runtime"]
    changed = _normalize_staged_configs(root, code, runtime)
    if not changed:
        return manifest
    helper = "profile_workspace.py"
    if helper in runtime and (root / helper).read_bytes() != Path(__file__).read_bytes():
        shutil.copyfile(__file__, root / helper)
        changed.add(helper)
    files = [{**file, "path": normalize_config_path(file["path"])} for file in manifest["required_files"]]
    updated = {**manifest, "required_files": files}
    if "fixed_config_dir" in updated:
        updated["fixed_config_dir"] = normalize_config_directory(updated["fixed_config_dir"])
    actual = _materialize(root, updated)
    actual["git_commit"] = _commit_sources(root, sorted(changed), "Migrate best configurations to configs/")
    _write(root / MANIFEST, _json_bytes(actual), replace=True)
    return actual


def clone(base, destination, *, proposal, comparison_run, shared_input=False):
    manifest, parent_sha = _verified(base)
    _require_string(proposal, "proposal_id")
    _require_string(comparison_run, "comparison_run_id")
    parent_commit = _git_baseline(base, manifest)
    candidate = {**manifest, "proposal_id": proposal, "comparison_run_id": comparison_run,
                 "parent_manifest_sha256": parent_sha, "parent_git_commit": parent_commit}
    candidate.pop("shared_input", None)
    if shared_input:
        _round_pt_link(manifest["pt_path"])
        if (destination.parent.name != "candidates"
                or base.resolve() != (destination.parent.parent / "baseline").resolve()):
            raise ValueError("A shared PT candidate requires the baseline of its own round")
        candidate["shared_input"] = True
    _copy_workspace(base, destination, manifest, _json_bytes(candidate), parent_commit, shared_input=shared_input)
    return candidate


def _linear_commits(root, base_commit, head):
    ancestry = _git(root, "rev-list", "--topo-order", "--parents", f"{base_commit}..{head}")
    child = head
    for line in ancestry.stdout.decode("ascii").splitlines():
        chain = line.split()
        if len(chain) != 2 or chain[0] != child:
            raise ValueError("Candidate history must be linear and descend from the selected baseline")
        commit, parent = chain
        yield parent, commit
        child = parent
    if child != base_commit:
        raise ValueError("Candidate history must be linear and descend from the selected baseline")


def _commit_candidate(root, candidate, base_commit, previous, actual, message):
    if candidate.get("parent_git_commit") != base_commit:
        raise ValueError("Clone the candidate from the current Git baseline before packaging")
    paths = _source_paths(actual)
    if actual["required_files"] == previous["required_files"]:
        raise ValueError("Candidate has no changes to package")
    head = _head(root)
    if head is None:
        raise ValueError("Candidate must have a Git HEAD")
    allowed = set(paths)
    if head == base_commit:
        staged = _git_paths(root, "diff", "--cached", "--no-ext-diff", "--no-renames", "--name-only", "-z", head, "--")
        worktree = _git_paths(root, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", head, "--")
        if (staged | worktree) - allowed:
            raise ValueError("Candidate changes are outside the profiling manifest's tracked scope")
        head = _commit_sources(root, paths, message if message is not None else f"Optimize {candidate['proposal_id']}")
    elif message is not None:
        existing = _git(root, "show", "-s", "--encoding=UTF-8", "--format=%B", head)
        if existing.stdout.decode("utf-8").rstrip("\n") != message.rstrip("\n"):
            raise ValueError("The existing candidate commit has a different message")

    _git_inventory(root, head, paths, "candidate")
    for parent, commit in _linear_commits(root, base_commit, head):
        changed = _git_paths(root, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", parent, commit, "--")
        if changed - allowed:
            raise ValueError(f"Candidate commit {commit} changes files outside the profiling manifest's tracked scope")
    patch = _git(root, "diff", "--binary", "--no-ext-diff", "--no-textconv",
                 "--src-prefix=a/", "--dst-prefix=b/", base_commit, head, "--", *paths).stdout
    return head, patch


def _zip_info(path, mode=0o644, *, file_type=stat.S_IFREG):
    info = zipfile.ZipInfo(path)
    info.create_system = 3
    info.external_attr = (file_type | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def _build_zip(target, root, manifest, manifest_bytes, patch):
    with zipfile.ZipFile(target, "w") as archive:
        for file in manifest["required_files"]:
            relative = file["path"]
            path = _required_file(root, manifest, relative)
            executable = relative.endswith(".sh") or bool(path.stat().st_mode & stat.S_IXUSR)
            mode = 0o755 if executable else 0o644
            digest = hashlib.sha256()
            with path.open("rb") as stream, archive.open(_zip_info(relative, mode), "w", force_zip64=True) as output:
                for data in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(data)
                    output.write(data)
            if digest.hexdigest() != file["sha256"]:
                raise ValueError(f"Required file changed during packaging: {relative}")
        if manifest.get("shared_input"):
            standalone = dict(manifest)
            del standalone["shared_input"]
            manifest_bytes = _json_bytes(standalone)
        archive.writestr(_zip_info(MANIFEST), manifest_bytes)
        archive.writestr(_zip_info(PATCH), patch)
        if _exists(root / ".gitignore"):
            archive.write(_regular_file(root, ".gitignore"), ".gitignore")
        for path in sorted(_directory(root / ".git").rglob("*")):
            relative = path.relative_to(root)
            if relative.parts[1] in {"hooks", "hooks-disabled"}:
                continue
            if stat.S_ISREG(_reject_link(path).st_mode):
                archive.write(path, relative.as_posix())


def package(base, root, archive=None, *, message=None):
    """Commit and verify an edited candidate, with an optional standalone archive."""
    if message is not None:
        _require_string(message, "commit message")
        message = message.replace("\r\n", "\n")
    with _exclusive(_directory(root) / ".profile-package.lock"):
        return _package(base, root, archive, message)


def _package(base, root, archive, message):
    previous, parent_sha = _verified(base)
    candidate, _ = _declared(root)
    if candidate.get("parent_manifest_sha256") != parent_sha:
        raise ValueError("Candidate does not belong to the supplied baseline manifest")
    _require_string(candidate["proposal_id"], "proposal_id")
    _require_string(candidate["comparison_run_id"], "comparison_run_id")
    for key in ("operator", "entry", "pt_path", "input_shapes"):
        if candidate.get(key) != previous.get(key):
            raise ValueError(f"Candidate changed baseline {key}")
    if {(file["path"], file["role"]) for file in candidate["required_files"]} != {
            (file["path"], file["role"]) for file in previous["required_files"]}:
        raise ValueError("Candidate runtime inventory differs from the baseline")
    if archive is not None:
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
    base_commit = _git_baseline(base, previous)
    head, patch = _commit_candidate(root, candidate, base_commit, previous, actual, message)
    if not patch:
        raise ValueError("Candidate has no changes to package")
    actual["git_commit"] = head
    manifest_bytes = _json_bytes(actual)
    patch_path = root / PATCH
    previous_patch = _regular_file(root, PATCH).read_bytes() if _exists(patch_path) else None
    previous_manifest = _regular_file(root, MANIFEST).read_bytes()
    staging_context = nullcontext()
    if archive is not None:
        archive.parent.mkdir(parents=True, exist_ok=True)
        staging_context = _stage_archive(archive)
    with staging_context as staged_zip:
        if staged_zip is not None:
            _build_zip(staged_zip, root, actual, manifest_bytes, patch)
        _write(patch_path, patch, replace=previous_patch is not None)
        try:
            _write(root / MANIFEST, manifest_bytes, replace=True)
            if staged_zip is not None:
                _publish_file(staged_zip, archive)
        except OSError:
            _write(root / MANIFEST, previous_manifest, replace=True)
            if previous_patch is None:
                patch_path.unlink()
            else:
                _write(patch_path, previous_patch, replace=True)
            raise
    return actual


def archive_round(root, *, replace=False):
    """Publish the round directory, its baseline, and committed candidates as one ZIP."""
    _directory(root)
    _parts(root.name)
    baseline = root / "baseline"
    baseline_sha = baseline_commit = None
    if _exists(baseline):
        _, baseline_sha = _verified(baseline)
        baseline_commit = _head(baseline)
        if baseline_commit is None:
            raise ValueError("The round baseline must have a Git commit")
    candidates = sorted(_directory(root / "candidates").iterdir())
    if not candidates:
        raise ValueError("The round has no candidates")
    shared_pts = {}
    for candidate in candidates:
        manifest = load_verified(candidate)
        if not manifest.get("git_commit") or _head(candidate) != manifest["git_commit"]:
            raise ValueError(f"Finalize the candidate Git commit before archiving: {candidate.name}")
        if baseline_commit is not None and (manifest.get("parent_git_commit") != baseline_commit
                                            or manifest.get("parent_manifest_sha256") != baseline_sha):
            raise ValueError(f"Candidate does not match the round baseline: {candidate.name}")
        if not _regular_file(candidate, PATCH).stat().st_size:
            raise ValueError(f"Empty Git patch: {candidate.name}")
        if manifest.get("shared_input"):
            relative = manifest["pt_path"]
            shared_pts[(candidate / relative).relative_to(root)] = _round_pt_link(relative)
    destination = root.with_name(root.name + ".zip")
    if _exists(destination):
        if not replace:
            raise FileExistsError(destination)
        _regular_file(root.parent, destination.name)
    with _stage_archive(destination) as staged:
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(root, root.name)
            for path in sorted(root.rglob("*")):
                relative = path.relative_to(root)
                parts = _parts(relative.as_posix())
                in_git_hooks = any(parent == ".git" and child in {"hooks", "hooks-disabled"}
                                   for parent, child in zip(parts, parts[1:]))
                if relative in shared_pts or "__pycache__" in parts or in_git_hooks:
                    continue
                mode = _reject_link(path).st_mode
                if path.name.endswith(".lock"):
                    raise ValueError(f"Active operation in round directory: {relative}")
                if not (stat.S_ISDIR(mode) or (stat.S_ISREG(mode) and path.suffix.casefold() != ".zip")):
                    raise ValueError(f"Unexpected member in round directory: {relative}")
                archive.write(path, f"{root.name}/{relative.as_posix()}")
            for relative, link in shared_pts.items():
                info = _zip_info(f"{root.name}/{relative.as_posix()}", 0o777, file_type=stat.S_IFLNK)
                archive.writestr(info, link.encode("utf-8"))
        with zipfile.ZipFile(staged) as archive:
            broken = archive.testzip()
            if broken is not None:
                raise ValueError(f"Round ZIP validation failed: {broken}")
        if replace:
            staged.replace(destination)
        else:
            _publish_file(staged, destination)
    return destination


def _manual_round(root):
    if root.parent.name != "candidates" or not (root.parent.parent / "round.json").is_file():
        return None
    plan = json.loads(_regular_file(root.parent.parent, "round.json").read_bytes())
    if not isinstance(plan, dict) or plan.get("phase") != "round" or not isinstance(plan.get("candidates"), list):
        return None
    manual = plan.get("manual_candidates", {})
    if not isinstance(manual, (list, dict)):
        raise ValueError("Invalid manual candidate list in round.json")
    if root.name in plan["candidates"] and root.name not in manual:
        return None
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", root.name) or root.name in {"baseline", "final", "full_opts"}:
        raise ValueError(f"Invalid manual candidate directory name: {root.name}")
    return plan


def _manual_mode(root, plan, entry):
    try:
        tree = ast.parse(_regular_file(root, "prof.py").read_bytes(), filename=str(root / "prof.py"))
    except SyntaxError as error:
        raise ValueError(f"Cannot read manual candidate prof.py: {error}") from error
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0
               for name in node.names if name.name == entry}
    fixed, tune = plan.get("fixed_module"), plan.get("tune_module")
    if fixed and modules == {fixed}:
        return "native"
    if tune and modules == {tune}:
        return "tune"
    raise ValueError(f"Import {entry} from {fixed} or {tune} in the committed prof.py")


def _manual_role(path, inherited):
    parts = _required_parts(path)
    if parts[0].casefold() == "inputs" or path.lower().endswith(".pt"):
        raise ValueError(f"Do not commit replay inputs in a manual candidate: {path}")
    if path in inherited:
        return inherited[path]
    directory = _config_root(path)
    if directory and directory.split("/")[-1] in (CONFIG_DIRECTORY, LEGACY_CONFIG_DIRECTORY):
        return "runtime"
    if path.lower().endswith(".py"):
        return "code"
    raise ValueError(f"Manual candidate tracks a file outside its profiling sources: {path}")


def _manual_clean_head(root):
    head = _head(root)
    if head is None:
        raise ValueError("A manual candidate needs the copied workspace's Git history")
    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all").stdout
    if status:
        paths = status.decode("utf-8", errors="replace").rstrip("\0").replace("\0", ", ")
        raise ValueError(f"Commit the manual candidate's changes before running: {paths}")
    return head


def _manual_inventory(root, declared, head, *, copied=None):
    inherited = {file["path"]: file["role"] for origin in (declared, copied or declared)
                 for file in origin["required_files"] if file["role"] != "input_pt"}
    tracked = _git_paths(root, "ls-tree", "-r", "--name-only", "-z", head) - {".gitignore"}
    runtime = {file["path"] for file in declared["required_files"] if file["role"] == "runtime"
               and not _config_root(file["path"])}
    if not runtime <= tracked:
        raise ValueError(f"Manual candidate is missing profiling runtime files: {sorted(runtime - tracked)}")
    return [{"path": path, "role": _manual_role(path, inherited)} for path in sorted(tracked)]


def _manual_commits(root, source_commit, head):
    commits = list(_linear_commits(root, source_commit, head))
    return [{"sha": commit,
             "message": _git(root, "show", "-s", "--encoding=UTF-8", "--format=%B", commit)
             .stdout.decode("utf-8").rstrip("\n")}
            for _, commit in reversed(commits)]


def _prepare_manual(root, plan):
    base = root.parent.parent / "baseline"
    base_manifest, base_digest = _verified(base)
    base_head = _head(base)
    if base_head is None or plan.get("case_commits", {}).get("baseline") != base_head:
        raise ValueError("The manual candidate's sibling baseline does not match this round")
    _git_baseline(base, base_manifest)
    with _exclusive(_directory(root) / ".profile-package.lock"):
        manifest, _ = _declared(root)
        for key in ("operator", "entry", "pt_path", "pt_sha256", "input_shapes"):
            if manifest.get(key) != base_manifest.get(key):
                raise ValueError(f"Manual candidate changed baseline {key}")
        head = _manual_clean_head(root)
        manual = manifest.get("manual")
        source_commit = manifest.get("git_commit", base_head)
        if isinstance(manual, dict) and manual.get("name") == root.name:
            source_commit = manual.get("source_commit")
        if not isinstance(source_commit, str) or not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", source_commit):
            raise ValueError("The copied workspace does not identify its original Git commit")
        history = list(_linear_commits(root, base_head, head))
        if source_commit not in {base_head, *(commit for _, commit in history)}:
            raise ValueError("Manual candidate HEAD must descend from its copied Git commit")
        commits = _manual_commits(root, source_commit, head)
        if not commits:
            raise ValueError("Commit at least one manual optimization in the copied candidate before running")

        files = _manual_inventory(root, base_manifest, head, copied=manifest)
        inherited = {file["path"]: file["role"] for origin in (base_manifest, manifest)
                     for file in origin["required_files"] if file["role"] != "input_pt"}
        for parent, commit in history:
            changed = _git_paths(root, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", parent, commit, "--")
            for path in changed - {".gitignore"}:
                _manual_role(path, inherited)
        mode = _manual_mode(root, plan, manifest["entry"])
        pt = manifest["pt_path"]
        candidate = {**manifest, "git_commit": head, "comparison_run_id": SAME_ROUND,
                     "proposal_id": f"{plan['round_id']}-manual-{root.name}-{head}",
                     "parent_git_commit": base_head, "parent_manifest_sha256": base_digest, "shared_input": True,
                     "manual": {"name": root.name, "source_commit": source_commit, "commits": commits, "mode": mode},
                     "required_files": [*files, {"path": pt, "role": "input_pt"}]}
        candidate.pop("manual_replay", None)
        candidate.pop("manual_replay_mode", None)
        candidate.pop("manual_origin", None)
        if "fixed_config_dir" in candidate:
            candidate["fixed_config_dir"] = config_directory(file["path"] for file in files)
            if candidate["fixed_config_dir"] is None:
                del candidate["fixed_config_dir"]
        actual = _materialize(root, candidate)
        check_build_collision(base_manifest, actual)
        check_build_collision(manifest, actual)
        paths = _git_paths(root, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", base_head, head, "--")
        paths.discard(".gitignore")
        if not paths:
            raise ValueError("The manual candidate has no profiling changes compared with the baseline")
        patch = _git(root, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames",
                     "--src-prefix=a/", "--dst-prefix=b/", base_head, head, "--").stdout
        actual["changes_patch_sha256"] = _sha256(patch)
        manifest_path = root / MANIFEST
        patch_path = root / PATCH
        old_patch = _regular_file(root, PATCH).read_bytes() if _exists(patch_path) else None
        if old_patch != patch:
            _write(patch_path, patch, replace=old_patch is not None)
        try:
            data = _json_bytes(actual)
            if manifest_path.read_bytes() != data:
                _write(manifest_path, data, replace=True)
        except OSError:
            if old_patch is None:
                patch_path.unlink()
            elif old_patch != patch:
                _write(patch_path, old_patch, replace=True)
            raise
        return actual


def prepare_manual(root):
    root = _directory(Path(root).absolute())
    plan = _manual_round(root)
    if plan is None:
        raise ValueError("Place a copied workspace under the current round's candidates directory")
    lock = root / ".prof.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Another profiling run holds {lock}") from error
    try:
        return _prepare_manual(root, plan)
    finally:
        lock.rmdir()


def _manual_tuning_mode(root, manifest):
    manual = manifest.get("manual")
    mode = manual.get("mode") if isinstance(manual, dict) else manifest.get("manual_replay_mode")
    if mode is None:
        return None
    if mode not in ("native", "tune"):
        raise ValueError("Invalid manual profiling mode")
    if _manual_clean_head(root) != manifest.get("git_commit"):
        raise ValueError("The manual Git HEAD changed after this run started")
    return "tuned" if mode == "tune" else "native"


def begin(root):
    root = Path(root).absolute()
    plan = _manual_round(root)
    if plan is not None:
        _prepare_manual(root, plan)
    manifest, manifest_sha = _verified(root)
    if manifest.get("shared_input"):
        _shared_pt_file(root, manifest["pt_path"], manifest["pt_sha256"], restore=True)
    result = {"run_id": uuid.uuid4().hex, "manifest_sha256": manifest_sha}
    mode = _manual_tuning_mode(root, manifest)
    return {**result, "tuning_mode": mode} if mode else result


def resume(root, run_id, tuning_mode):
    manifest, manifest_sha = _verified(root)
    manual_mode = _manual_tuning_mode(root, manifest)
    run = json.loads(_regular_file(root, f"output/{RUN}").read_bytes())
    if not isinstance(run, dict) or any(run.get(key) != value for key, value in {
        "run_id": run_id, "schema_version": SCHEMA_VERSION, "manifest_sha256": manifest_sha,
        "build_sha256": manifest["build_sha256"], "pt_sha256": manifest["pt_sha256"],
    }.items()):
        raise ValueError("The cached benchmark does not match the current workspace and run ID")
    environment = run.get("environment")
    extra = environment.get("extra") if isinstance(environment, dict) else None
    if not isinstance(extra, dict) or extra.get("tuning_mode") != (manual_mode or tuning_mode):
        raise ValueError("The cached benchmark does not match the generated profiling recipe")
    result = {"run_id": run_id, "manifest_sha256": manifest_sha}
    return {**result, "tuning_mode": manual_mode} if manual_mode else result


def exported_config_directory(root):
    """Read an older return at its recorded location without mixing snapshots."""
    output = root / "output"
    current = output / CONFIG_DIRECTORY
    legacy = output / LEGACY_CONFIG_DIRECTORY
    if _exists(legacy) and any(_directory(legacy).rglob("*.json")):
        _check_config_roots(output)
        return legacy
    return current


def _effective_configs(root):
    directory = exported_config_directory(root)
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


def finish(root, token, environment, *, comparison_run=None, tuning_mode=None):
    manifest, manifest_sha = _verified(root)
    manual_mode = _manual_tuning_mode(root, manifest)
    if manual_mode and tuning_mode not in (None, manual_mode):
        raise ValueError("The manual profiling run used a different tuning mode")
    tuning_mode = manual_mode or tuning_mode
    if not isinstance(token, dict) or token.get("manifest_sha256") != manifest_sha:
        raise ValueError("The worktree manifest changed after this run started")
    run_id = token.get("run_id")
    if not isinstance(run_id, str) or len(run_id) != 32 or uuid.UUID(hex=run_id).hex != run_id:
        raise ValueError("Invalid profiling run ID")
    if not isinstance(environment, dict):
        raise ValueError("The environment metadata must be a JSON object")
    if tuning_mode is not None:
        if tuning_mode not in ("native", "tuned"):
            raise ValueError("Invalid benchmark tuning mode")
        extra = environment.get("extra", {})
        if not isinstance(extra, dict):
            raise ValueError("Extra environment metadata must be a JSON object")
        environment = {**environment, "extra": {**extra, "tuning_mode": tuning_mode}}
    output = _directory(root / "output")
    record = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "manifest_sha256": manifest_sha,
              "environment": environment, "effective_configs": _effective_configs(root),
              **{field: manifest[field] for field in IDENTITY_FIELDS}}
    if manifest["comparison_run_id"] == SAME_ROUND:
        if comparison_run is not None and (
            not isinstance(comparison_run, str) or len(comparison_run) != 32
            or uuid.UUID(hex=comparison_run).hex != comparison_run or comparison_run == run_id
        ):
            raise ValueError("Invalid same-round baseline run ID")
        record["comparison_run_id"] = comparison_run
    for field in ("input_shape_sha256", "case_sha256"):
        if field in manifest:
            record[field] = manifest[field]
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
    seal_parser.add_argument("--input-shapes", type=Path)
    for name in ("seal", "verify", "begin", "finish", "resume", "prepare-manual"):
        command = seal_parser if name == "seal" else commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "finish":
            command.add_argument("--token", required=True)
            command.add_argument("--environment", type=Path, required=True)
            command.add_argument("--tuning-mode", choices=("native", "tuned"))
        if name == "resume":
            command.add_argument("--run-id", required=True)
            command.add_argument("--tuning-mode", required=True, choices=("native", "tuned"))
    clone_parser = commands.add_parser("clone", help="copy only required files into a candidate")
    clone_parser.add_argument("base", type=Path)
    clone_parser.add_argument("destination", type=Path)
    clone_parser.add_argument("--proposal", required=True)
    clone_parser.add_argument("--comparison-run", required=True)
    package_parser = commands.add_parser("package", help="commit a candidate and write its Git diff")
    package_parser.add_argument("base", type=Path)
    package_parser.add_argument("root", type=Path)
    package_parser.add_argument("--zip", type=Path)
    commit_message = package_parser.add_mutually_exclusive_group()
    commit_message.add_argument("--message", help="subject and detailed body for the candidate commit")
    commit_message.add_argument("--message-file", type=Path, help="read the candidate commit message from UTF-8 text")
    archive_parser = commands.add_parser("archive-round", help="write the entire round to one sibling ZIP")
    archive_parser.add_argument("root", type=Path)
    archive_parser.add_argument("--replace", action="store_true", help="replace the existing round ZIP after validation")
    args = parser.parse_args()
    try:
        if args.command == "seal":
            result = seal(args.root, operator=args.operator, entry=args.entry, pt=args.pt, code=args.code,
                          runtime=args.runtime, proposal=args.proposal, comparison_run=args.comparison_run,
                          input_shapes=json.loads(args.input_shapes.read_bytes()) if args.input_shapes else None)
        elif args.command == "verify":
            result = load_verified(args.root)
        elif args.command == "clone":
            result = clone(args.base, args.destination, proposal=args.proposal, comparison_run=args.comparison_run)
        elif args.command == "package":
            message = args.message_file.read_text(encoding="utf-8-sig") if args.message_file else args.message
            result = package(args.base, args.root, args.zip, message=message)
        elif args.command == "archive-round":
            result = {"archive": str(archive_round(args.root, replace=args.replace))}
        elif args.command == "begin":
            result = begin(args.root)
        elif args.command == "prepare-manual":
            result = prepare_manual(args.root)
        elif args.command == "resume":
            result = resume(args.root, args.run_id, args.tuning_mode)
        else:
            result = finish(args.root, json.loads(args.token), json.loads(args.environment.read_bytes()),
                            comparison_run=os.environ.get(COMPARISON_RUN_ENV), tuning_mode=args.tuning_mode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
