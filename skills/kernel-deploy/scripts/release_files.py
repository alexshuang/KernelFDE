"""Byte-preserving release snapshots, Git patches and guarded publication."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import uuid


_DEVICES = {"CON", "NUL", "AUX", "PRN", "CONIN$", "CONOUT$"} | {
    prefix + suffix for prefix in ("COM", "LPT") for suffix in "123456789¹²³"
}


def _names(names: Iterable[str]) -> list[str]:
    """Reject paths that would escape, alias each other or address Git metadata."""
    files, spellings, directories = set(), {}, set()
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"Expected a relative POSIX file name: {name!r}")
        parts = name.split("/")
        for i, part in enumerate(parts, 1):
            device = part.split(".", 1)[0].rstrip().upper()
            if (not part or part.endswith((" ", ".")) or part.casefold() == ".git"
                    or any(c in '<>:"\\|?*' or ord(c) < 32 for c in part)
                    or device in _DEVICES):
                raise ValueError(f"Unsafe release path: {name!r}")
            prefix = "/".join(parts[:i])
            if spellings.setdefault(prefix.casefold(), prefix) != prefix:
                raise ValueError(f"Case-insensitive release path collision: {name!r}")
            if i < len(parts):
                directories.add(prefix)
        files.add(name)
    if files & directories:
        raise ValueError("A release file cannot also be a parent directory")
    return sorted(files)


def _exists(path: Path, *, directory=False) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode)):
        raise ValueError(f"Unexpected file type or link in release path: {path}")
    return True


def _directory(path: Path, created: list[Path] | None = None) -> bool:
    for parent in (*reversed(path.parents), path):
        if not _exists(parent, directory=True):
            if created is None:
                return False
            parent.mkdir()
            created.append(parent)
    return True


def read_files(root: Path, names: Iterable[str]) -> dict[str, bytes]:
    """Read only requested regular files, ignoring absent paths."""
    root = Path(root).absolute()
    result = {}
    for name in _names(names):
        path = root / name
        if _directory(path.parent) and _exists(path):
            result[name] = path.read_bytes()
    return result


def _git(repo, *args, data=None):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1")
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.filemode=false",
         "-c", "core.longpaths=true", *args],
        cwd=repo, env=env, input=data, capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"Git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def _stage_tree(repo, files, previous=()):
    for name in set(previous) - files.keys():
        (repo / name).unlink()
    for name, data in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _git(repo, "add", "--force", "--all", "--", ".")
    return _git(repo, "write-tree").strip().decode("ascii")


@contextmanager
def _snapshot(files):
    # Never use the source or destination Git index, attributes or ignore rules.
    with tempfile.TemporaryDirectory() as temp:
        repo = Path(temp)
        _git(repo, "init", "--quiet", "--template=")
        attributes = repo / ".git/info/attributes"
        attributes.parent.mkdir(exist_ok=True)
        attributes.write_bytes(b"* -text -ident -filter !working-tree-encoding !diff\n")
        yield repo, _stage_tree(repo, files)


def _apply(repo, patch, reverse):
    flags = ["--reverse"] if reverse else []
    _git(repo, "apply", "--cached", "--whitespace=nowarn", *flags, "-", data=patch)


def make_patch(before: dict[str, bytes], after: dict[str, bytes]) -> bytes:
    """Generate a destination-relative patch and check both directions in isolation."""
    _names(before.keys() | after.keys())
    if before == after:
        return b""
    with _snapshot(before) as (repo, old):
        new = _stage_tree(repo, after, before)
        patch = _git(repo, "diff", "--cached", "--binary", "--full-index", "--no-renames",
                     "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", old)
        for reverse, expected in ((True, old), (False, new)):
            _apply(repo, patch, reverse)
            if _git(repo, "write-tree").strip().decode("ascii") != expected:
                raise ValueError("Release patch does not reproduce the expected tree")
        return patch


def apply_patch_bytes(before: dict[str, bytes], patch: bytes, *, reverse=False) -> dict[str, bytes]:
    """Apply to a temporary index, checking all paths and modes before checkout."""
    _names(before)
    if not patch:
        return before.copy()
    with _snapshot(before) as (repo, _):
        _apply(repo, patch, reverse)
        names = []
        for row in _git(repo, "ls-files", "--stage", "-z").split(b"\0"):
            if row:
                if not row.startswith(b"100644 "):
                    raise ValueError("Release patches must contain only regular file contents")
                names.append(row.split(b"\t", 1)[1].decode("utf-8"))
        _names([*before, *names])
        _git(repo, "checkout-index", "--all", "--force")
        return read_files(repo, names)


def _temporary(path, data, cleanup):
    staged = path.with_name(f".release-{uuid.uuid4().hex}")
    with staged.open("xb") as stream:
        cleanup.callback(staged.unlink, missing_ok=True)
        stream.write(data)
    if os.name != "nt" and _exists(path):
        staged.chmod(stat.S_IMODE(path.stat().st_mode))
    return staged


def _install(path, staged, existed):
    if staged is None:
        path.unlink()
    elif existed:
        os.replace(staged, path)
    elif os.name == "nt":
        os.rename(staged, path)  # Windows rejects an existing target.
    else:
        os.link(staged, path)


def _check_snapshot(root, names, expected):
    current = read_files(root, names)
    for name in names:
        if current.get(name) != expected.get(name):
            raise ValueError(f"Release file changed since snapshot: {root / name}")


def publish(root: Path, before: dict[str, bytes], after: dict[str, bytes]) -> None:
    """Replace only the managed files. Stage both directions before the first write."""
    root = Path(root).absolute()
    names = _names(before.keys() | after.keys())
    _check_snapshot(root, names, before)
    changed = [name for name in names if before.get(name) != after.get(name)]
    created, installed = [], []
    try:
        with ExitStack() as cleanup:
            staged, backups = {}, {}
            for name in changed:
                path = root / name
                _directory(path.parent, created)
                if name in after:
                    staged[name] = _temporary(path, after[name], cleanup)
                if name in before:
                    backups[name] = _temporary(path, before[name], cleanup)
            try:
                for name in changed:
                    _check_snapshot(root, [name], before)
                    _install(root / name, staged.get(name), name in before)
                    installed.append(name)
                _check_snapshot(root, names, after)
            except BaseException as error:
                for name in reversed(installed):
                    try:
                        _check_snapshot(root, [name], after)
                        _install(root / name, backups.get(name), name in after)
                    except (ValueError, OSError) as rollback:
                        error.add_note(f"Could not restore {root / name}: {rollback}")
                raise
    except BaseException:
        for directory in reversed(created):
            try:
                directory.rmdir()
            except OSError:
                pass  # Keep any unrelated files created during the deployment.
        raise
    # Only remove empty ancestors of deleted files, after backup cleanup.
    # Directory migrations and rollback must not leave obsolete roots behind.
    for name in before.keys() - after.keys():
        for parent in Path(name).parents:
            if not parent.parts:
                break
            directory = root / parent
            try:
                if _directory(directory):
                    directory.rmdir()
            except (OSError, ValueError):
                break  # Nonempty or no longer a real directory. Leave it alone.
