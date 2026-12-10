"""Open an existing KernelFDE workspace or a safely extracted round archive."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import stat
import sys
import tarfile
import tempfile
from unicodedata import normalize
import zipfile


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standalone-triton-op" / "scripts"))
import profile_workspace as workspace


DESCRIPTOR = "round.json"
PHASES = {"initial", "candidates", "final", "round"}


def input_kind(root: Path) -> str:
    """Use a versioned phase descriptor when present and recognize old round layouts."""
    root = workspace._directory(Path(root))
    if workspace._exists(root / DESCRIPTOR):
        descriptor = json.loads(workspace._regular_file(root, DESCRIPTOR).read_bytes())
        if (not isinstance(descriptor, dict) or type(descriptor.get("schema_version")) is not int
                or descriptor["schema_version"] != 1 or not isinstance(descriptor.get("phase"), str)
                or descriptor["phase"] not in PHASES):
            raise ValueError(f"Invalid KernelFDE round descriptor: {root / DESCRIPTOR}")
        return descriptor["phase"]
    if workspace._exists(root / "candidates") and workspace._exists(root / "run_round.py"):
        workspace._directory(root / "candidates")
        workspace._regular_file(root, "run_round.py")
        return "candidates"
    return "initial"


def _member_parts(name, directory, archive_type, existing, members):
    parts = tuple(workspace._parts(name.removesuffix("/") if directory else name))
    if any(part.split(".", 1)[0].rstrip(" ").casefold() in workspace.WINDOWS_DEVICES for part in parts):
        raise ValueError(f"Invalid portable relative path: {name!r}")
    if parts in members:
        raise ValueError(f"Duplicate {archive_type} member: {name}")
    for end in range(1, len(parts) + 1):
        prefix = parts[:end]
        key = tuple(normalize("NFC", part).casefold() for part in prefix)
        record = prefix, directory or end < len(parts)
        if existing.setdefault(key, record) != record:
            raise ValueError(f"Conflicting {archive_type} paths: {name}")
    return parts


def _members(archive: zipfile.ZipFile):
    existing = {}
    members = {}
    for member in archive.infolist():
        name = member.orig_filename
        directory = name.endswith("/")
        expected = stat.S_IFDIR if directory else stat.S_IFREG
        kind = stat.S_IFMT(member.external_attr >> 16)
        if kind not in {0, expected} and (directory or kind != stat.S_IFLNK or member.create_system != 3):
            raise ValueError(f"Unexpected ZIP member type: {name}")
        if member.flag_bits & 1:
            raise ValueError(f"Encrypted ZIP member: {name}")
        parts = _member_parts(name, directory, "ZIP", existing, members)
        members[parts] = member
    return members


def _tar_members(archive: tarfile.TarFile):
    existing = {}
    members = {}
    allowed = (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE, tarfile.SYMTYPE)
    for member in archive:
        if member.type not in allowed or member.issparse() or member.size < 0:
            raise ValueError(f"Unexpected TAR.GZ member type: {member.name}")
        if not member.isfile() and member.size:
            raise ValueError(f"Unexpected TAR.GZ data in a non-file member: {member.name}")
        parts = _member_parts(member.name, member.isdir(), "TAR.GZ", existing, members)
        members[parts] = member
    return members


def _archive_root(directory: Path, archive_type: str) -> Path:
    if (any(workspace._exists(directory / name) for name in (DESCRIPTOR, workspace.MANIFEST))
            or ((directory / "prof.sh").is_file() and (directory / "inputs").is_dir())
            or input_kind(directory) == "candidates"):
        return directory
    children = list(directory.iterdir())
    if len(children) != 1 or not children[0].is_dir():
        raise ValueError(f"{archive_type} must contain one round directory or a flat profiling workspace")
    return children[0]


def _extract_shared_pt(root: Path, links: list, archive_type: str, matches_target) -> None:
    for path, name, _ in links:
        if not path.is_relative_to(root):
            raise ValueError(f"Unexpected {archive_type} symlink: {name}")
        parts = path.relative_to(root).parts
        if len(parts) != 4 or parts[0] != "candidates" or parts[2] != "inputs" or not parts[3].endswith(".pt"):
            raise ValueError(f"Unexpected {archive_type} symlink: {name}")
    baseline, baseline_digest = workspace._verified(root / "baseline")
    link = workspace._round_pt_link(baseline["pt_path"]).encode("utf-8")
    for path, name, member in links:
        relative = path.relative_to(root)
        if ("/".join(relative.parts[2:]) != baseline["pt_path"]
                or not matches_target(member, link)):
            raise ValueError(f"Unexpected {archive_type} symlink: {name}")
        case = root / "candidates" / relative.parts[1]
        manifest, _ = workspace._declared(case)
        if (manifest.get("shared_input") is not True or manifest["pt_path"] != baseline["pt_path"]
                or manifest.get("parent_manifest_sha256") != baseline_digest
                or manifest["pt_sha256"] != baseline["pt_sha256"]):
            raise ValueError(f"Unverified {archive_type} symlink: {name}")
        # A verified path marker is accepted by the workspace on Linux and Windows.
        with path.open("xb") as output:
            output.write(link)


def _extract_zip(archive: zipfile.ZipFile, directory: Path) -> Path:
    links = []
    for parts, member in _members(archive).items():
        path = directory.joinpath(*parts)
        if member.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if stat.S_ISLNK(member.external_attr >> 16):
            links.append((path, member.orig_filename, member))
            continue
        with archive.open(member) as source, path.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        if member.external_attr >> 16 & stat.S_IXUSR:
            path.chmod(0o755)
    root = _archive_root(directory, "ZIP")
    if links:
        _extract_shared_pt(
            root, links, "ZIP", lambda member, link: member.file_size == len(link) and archive.read(member) == link,
        )
    return root


def _extract_tar(archive: tarfile.TarFile, directory: Path) -> Path:
    links = []
    for parts, member in _tar_members(archive).items():
        path = directory.joinpath(*parts)
        if member.isdir():
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if member.issym():
            links.append((path, member.name, member))
            continue
        with archive.extractfile(member) as source, path.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        if member.mode & stat.S_IXUSR:
            path.chmod(0o755)
    root = _archive_root(directory, "TAR.GZ")
    if links:
        _extract_shared_pt(root, links, "TAR.GZ", lambda member, link: member.linkname == link.decode("utf-8"))
    return root


@contextmanager
def open_round_input(source: Path, *, temp_parent: Path | None = None):
    """Yield the input directory for the lifetime of the context."""
    source = Path(source).absolute()
    mode = workspace._reject_link(source).st_mode
    if stat.S_ISDIR(mode):
        yield source
        return
    is_zip = source.suffix.casefold() == ".zip"
    is_tar = source.name.casefold().endswith(".tar.gz")
    if not stat.S_ISREG(mode) or not (is_zip or is_tar):
        raise ValueError(f"Expected a round directory, ZIP or TAR.GZ: {source}")
    with tempfile.TemporaryDirectory(prefix="kernelfde-round-input-", dir=temp_parent) as temporary:
        directory = Path(temporary)
        if is_zip:
            try:
                with zipfile.ZipFile(source) as archive:
                    root = _extract_zip(archive, directory)
            except (zipfile.BadZipFile, NotImplementedError) as error:
                raise ValueError(f"Cannot read round ZIP {source}: {error}") from error
        else:
            try:
                with tarfile.open(source, "r:gz") as archive:
                    root = _extract_tar(archive, directory)
            except (tarfile.TarError, EOFError) as error:
                raise ValueError(f"Cannot read round TAR.GZ {source}: {error}") from error
        yield root
