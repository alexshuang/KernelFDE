"""Validate skill documents and protect existing HCU operator knowledge."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
REFERENCES = "skills/hcu-triton-optimization/references"
INDEX = f"{REFERENCES}/index.md"
OPERATORS = f"{REFERENCES}/operators"
FAMILIES = f"{REFERENCES}/families"
OPERATOR_SECTION = "算子专用技能"
FAMILY_SECTION = "算子族技能"
OPERATOR_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*(?:\.[A-Za-z_]\w*){2,}", re.ASCII)
LEGACY_ID = "decode_attention_fwd"
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
LINK_DESTINATION = r"(?:<([^>\n]+)>|([^\s()<>]+))"
INLINE = re.compile(
    r"(?<!`)(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
    r"|(?<!\\)\[[^\]\n]+\]\(\s*" + LINK_DESTINATION
    + r"(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*" + LINK_DESTINATION)
OPERATOR_ROW = re.compile(r"^\s*[-*+]\s+\[([^\]]+)\]\(([^)\s]+)\)")
FAMILY_ROW = re.compile(r"^\s*\|\s*([^|]+?)\s*\|[^|]*\|\s*\[[^\]]+\]\(([^)\s]+)\)\s*\|\s*$")
FAMILY_DIVIDER = re.compile(r"^\s*\|[\s|:-]+$")
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Entry:
    path: str
    row: str


def git(root, *args):
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith("GIT_")}
    result = subprocess.run(["git", "--literal-pathspecs", *args], cwd=root, env=env, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout.decode("utf-8")


def markdown_lines(text):
    fence = ""
    for number, line in enumerate(text.splitlines(), 1):
        match = FENCE.match(line)
        if fence:
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = ""
        elif match:
            fence = match[1]
        else:
            yield number, line


def local_links(text):
    for number, line in markdown_lines(text):
        reference = REFERENCE.match(line)
        destinations = [reference[1] or reference[2]] if reference else []
        destinations.extend(match[2] or match[3] for match in INLINE.finditer(line) if not match[1])
        for destination in destinations:
            url = urlsplit(destination)
            if url.path and not url.scheme and not url.netloc:
                yield number, unquote(url.path)


def skill_metadata(path, text, errors):
    lines = text.splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        errors.append(f"{path}: missing skill frontmatter")
        return
    fields = {"name": [], "description": []}
    frontmatter = lines[1:lines.index("---", 1)]
    for number, line in enumerate(frontmatter):
        key, separator, value = line.partition(":")
        if not separator or key not in fields:
            continue
        value = value.strip()
        if key == "description" and re.fullmatch(r"[|>][-+]?", value):
            first_line = next((part for part in frontmatter[number + 1:] if part.strip()), "")
            value = first_line.strip() if first_line.startswith(" ") else ""
        if len(value) >= 2 and value[0] in "\"'" and value[0] == value[-1]:
            value = value[1:-1].strip()
        fields[key].append(value)
    expected = PurePosixPath(path).parent.name
    if fields["name"] != [expected]:
        errors.append(f"{path}: skill name must be {expected!r}")
    description = fields["description"]
    if len(description) != 1 or description[0].lower() in {"", "~", "null"}:
        errors.append(f"{path}: expected one nonempty skill description")


def read_index(text, errors):
    entries = {OPERATOR_SECTION: {}, FAMILY_SECTION: {}}
    sections = set()
    paths = set()
    section = ""
    for number, row in markdown_lines(text):
        heading = HEADING.match(row)
        if heading and len(heading[1]) <= 2:
            section = heading[2]
            if section in entries and section in sections:
                errors.append(f"{INDEX}:{number}: duplicate knowledge index section {section}")
            sections.add(section)
            continue
        if section == OPERATOR_SECTION and re.match(r"^\s*[-+*]\s+", row):
            match = OPERATOR_ROW.match(row)
            kind = "operators"
        elif section == FAMILY_SECTION and row.lstrip().startswith("|"):
            if FAMILY_DIVIDER.fullmatch(row) or row.lstrip().startswith("| 算子族 |"):
                continue
            match = FAMILY_ROW.fullmatch(row)
            kind = "families"
        else:
            continue
        location = f"{INDEX}:{number}"
        if not match:
            errors.append(f"{location}: malformed {kind} index entry")
            continue
        identity, target = match[1].strip("` "), match[2]
        if kind == "operators" and identity != LEGACY_ID and not OPERATOR_ID.fullmatch(identity):
            errors.append(f"{location}: operator ID {identity!r} must include project, module, and entry")
        if not re.fullmatch(rf"{kind}/[a-z0-9]+(?:-[a-z0-9]+)*-optimization/SKILL\.md", target):
            errors.append(f"{location}: invalid {kind} skill path {target!r}")
            continue
        path = f"{REFERENCES}/{target}"
        if identity in entries[section]:
            errors.append(f"{location}: duplicate ID {identity!r}")
        if path in paths:
            errors.append(f"{location}: duplicate skill path {target!r}")
        paths.add(path)
        entries[section][identity] = Entry(path, row)
    for section in sorted(entries.keys() - sections):
        errors.append(f"{INDEX}: missing knowledge index section {section}")
    return entries


def compare_operators(root, base, operators, errors):
    commit = git(root, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
    if not git(root, "ls-tree", "--name-only", commit, "--", INDEX).strip():
        return
    previous = read_index(git(root, "show", f"{commit}:{INDEX}"), errors)[OPERATOR_SECTION]
    adding_operators = bool(operators.keys() - previous.keys())
    for identity, entry in previous.items():
        current = operators.get(identity)
        if current is None or current.path != entry.path:
            errors.append(f"{INDEX}: existing operator {identity!r} must keep {entry.path}")
        elif adding_operators and current.row != entry.row:
            errors.append(f"{INDEX}: keep the existing index row for {identity!r} when adding operators")
    if adding_operators and previous:
        directories = sorted({str(PurePosixPath(entry.path).parent) for entry in previous.values()})
        changed = git(root, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z",
                      commit, "--", *directories)
        untracked = git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *directories)
        for path in sorted(set((changed + untracked).split("\0")) - {""}):
            errors.append(f"{path}: keep existing operator files intact when adding operators")


def check(root, base=None):
    tracked = {}
    for record in git(root, "ls-files", "--stage", "-z").split("\0"):
        if record:
            metadata, path = record.split("\t", 1)
            tracked[path] = metadata.split(" ", 1)[0]
    proposed = git(root, "ls-files", "--others", "--exclude-standard", "-z", "--",
                   "README.md", "skills", "tools", ".github")
    paths = tracked.keys() | (set(proposed.split("\0")) - {""})
    protected = {INDEX, OPERATORS, FAMILIES}
    protected.update(path for path in paths if path.startswith((f"{OPERATORS}/", f"{FAMILIES}/")) or (
        path.startswith("skills/") and path.endswith("/SKILL.md")
    ))
    protected.update({parent.as_posix() for path in protected for parent in PurePosixPath(path).parents})
    symlinks = {path for path in protected if tracked.get(path) == "120000" or (root / path).is_symlink()}
    errors = [f"{path}: use a regular path for skill metadata and operator knowledge" for path in sorted(symlinks)]
    files = {path for path in paths if (root / path).is_file() and not (
        path in symlinks or any(parent.as_posix() in symlinks for parent in PurePosixPath(path).parents)
    )}
    directories = {parent.as_posix() for path in files for parent in PurePosixPath(path).parents}
    index_text = ""
    for path in sorted(files):
        if path != "README.md" and not (path.startswith("skills/") and path.endswith(".md")):
            continue
        text = (root / path).read_text(encoding="utf-8")
        if path.endswith("/SKILL.md"):
            skill_metadata(path, text, errors)
        if path == INDEX:
            index_text = text
        for number, destination in local_links(text):
            target = posixpath.normpath(posixpath.join(posixpath.dirname(path), destination))
            if destination.startswith("/"):
                target = posixpath.normpath(destination.lstrip("/"))
            if target not in files and target not in directories:
                errors.append(f"{path}:{number}: missing local link target {destination!r}")

    index = read_index(index_text, errors)
    indexed = {entry.path for entries in index.values() for entry in entries.values()}
    for path in sorted(indexed - files):
        errors.append(f"{path}: indexed skill must be a regular SKILL.md file")
    for path in sorted(files - indexed):
        if path.startswith((f"{OPERATORS}/", f"{FAMILIES}/")) and path.endswith("/SKILL.md"):
            errors.append(f"{path}: missing entry in {INDEX}")
    if base is not None:
        compare_operators(root, base, index[OPERATOR_SECTION], errors)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="compare operator entries to this Git commit")
    args = parser.parse_args()
    try:
        errors = check(ROOT, args.base)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Skill knowledge check passed.")


if __name__ == "__main__":
    main()
