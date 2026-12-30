"""Static checks and file-level merging for standalone operator packages."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import sys

from release_files import read_files

# Use the same manifest and HCU config validation as the optimization pipeline.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standalone-triton-op/scripts"))
try:
    import profile_workspace as workspace
finally:
    sys.path.pop(0)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def inventory(files):
    return {name: digest(data) for name, data in sorted(files.items())}


def main_files(stem):
    return f"{stem}.py", f"bench_{stem}.py", f"tune_{stem}.py"


def identify(source):
    manifest = workspace.load_verified(source)
    op, entry = manifest["operator"], manifest["entry"]
    if not re.fullmatch(r"[A-Za-z0-9_][\w.-]*", op) or not entry.isidentifier():
        raise ValueError("Invalid operator or entry")
    workspace._parts(op)
    stems = []
    for file in source.glob("bench_*.py"):
        stem = file.stem[6:]
        if not stem.isidentifier() or not all((source / name).is_file() for name in main_files(stem)):
            continue
        tree = ast.parse(read_files(source, [stem + ".py"])[stem + ".py"])
        if any(isinstance(node, ast.FunctionDef) and node.name == entry for node in tree.body):
            stems.append(stem)
    if len(stems) != 1:
        raise ValueError(f"Expected one operator/bench/tune triplet for {entry}, found {stems}")
    return manifest, stems[0]


def _imports(data):
    for node in ast.walk(ast.parse(data)):
        if isinstance(node, ast.ImportFrom):
            if node.level > 1 or (node.level and "." in (node.module or "")):
                raise ValueError("Only same-directory operator dependencies are supported")
            if node.module:
                yield node.module, [item.name for item in node.names], bool(node.level)
            elif node.level:
                for item in node.names:
                    yield item.name, [], True
        elif isinstance(node, ast.Import):
            for item in node.names:
                yield item.name, [], False


def _api(data):
    """Compare exported symbols and function signatures without importing GPU modules."""
    symbols = {}
    for node in ast.parse(data).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols[node.name] = (
                "def", ast.dump(node.args),
            )
        elif isinstance(node, ast.ClassDef):
            symbols[node.name] = ("class",)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    symbols[target.id] = ("value",)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                symbols[item.asname or item.name] = ("import",)
    return symbols


def dependencies(stem, source, dest):
    """Return raw source and existing destination closures, plus the merged modules."""
    main = main_files(stem)
    incoming, old = read_files(source, main), read_files(dest, main)
    merged = {**incoming, **old}
    required = {}
    queue = list(incoming.values()) + list(old.values())
    seen = set(main)
    while queue:
        for module, imports, relative in _imports(queue.pop()):
            if not module.isidentifier() or module in sys.stdlib_module_names or module in ("torch", "triton"):
                continue
            name = module + ".py"
            if name not in seen:
                src, dst = read_files(source, [name]), read_files(dest, [name])
                if not src and not dst:
                    if relative:
                        raise ValueError(f"Missing local dependency {name}")
                    continue
                seen.add(name)
                incoming.update(src)
                old.update(dst)
                merged.update(src)
                merged.update(dst)
                queue.extend(src.values())
                queue.extend(dst.values())
            if name not in main:
                required.setdefault(name, set()).update(imports)
    for name, names in required.items():
        existing = _api(merged[name])
        expected = _api(incoming.get(name, merged[name]))
        for symbol in names:
            if symbol not in existing or symbol in expected and existing[symbol] != expected[symbol]:
                raise ValueError(f"Incompatible local dependency {name}: {symbol}")
    return incoming, old, merged


def config_files(root, folder=None):
    """Keep the paths on disk for snapshots. Never silently mix config roots."""
    folders = (workspace.CONFIG_DIRECTORY, workspace.LEGACY_CONFIG_DIRECTORY)
    if folder == workspace.LEGACY_FIXED_CONFIG_DIRECTORY:
        folders += (folder,)
    paths = []
    for name in folders:
        directory = root / name
        if not directory.exists():
            continue
        workspace._directory(directory)
        for file in directory.rglob("*.json"):
            if file.name == "config.json" or workspace.CONFIG_EXPORT.fullmatch(file.name):
                paths.append(file.relative_to(root).as_posix())
    actual = workspace.config_directory(paths)
    if folder and actual and folder != actual:
        raise ValueError(f"Configuration directory differs from manifest: {actual} != {folder}")
    return read_files(root, paths)


def snapshot_configs(files):
    folder = workspace.config_directory(files)
    return {name: data for name, data in files.items() if folder and name.startswith(f"{folder}/")}


def normalize_package(files):
    """Migrate derived copies only. Preserve all config bytes and subdirectories."""
    workspace.config_directory(files)  # Reject mixed roots before remapping paths.
    return {workspace.normalize_config_path(name): workspace.normalize_config_loader(data)
            if name.endswith(".py") else data for name, data in files.items()}


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON key {key!r}")
        data[key] = value
    return data


def config_groups(files):
    """(kernel, device) -> (filename, key mapping), including Hcutune directory exports."""
    workspace.config_directory(files)
    groups = {}
    for name, data in files.items():
        path = Path(name)
        obj = json.loads(data, object_pairs_hook=_unique)
        config = obj.get("config") if isinstance(obj, dict) else None
        if not isinstance(config, dict) or not config:
            raise ValueError(f"Missing config mapping: {name}")
        if path.name == "config.json" and len(path.parts) >= 4 and all(k.startswith("(") for k in config):
            # configs/<kernel>/<device>/config.json
            label = path.parent.name.removeprefix("device=")
            export = f"{path.parent.parent.name}-device={label}.json"
            if not workspace.CONFIG_EXPORT.fullmatch(export):
                raise ValueError(f"Invalid export path {name}")
            path = Path(export)
        for identity, entries in workspace._config_groups(obj, str(path)):
            workspace._validate_launch_options(entries, name)
            if identity in groups:
                # An existing config.json can coexist with its identical device
                # export. The native decode loader only opens the latter.
                previous, prior = groups[identity]
                if prior != entries or (Path(previous).name == "config.json") == (Path(name).name == "config.json"):
                    raise ValueError(f"Duplicate or conflicting config for {identity} in {name}")
                if Path(name).name == "config.json":
                    continue
            groups[identity] = (name, entries)
    return groups


def _may_affect(kernel, key, cases):
    """Exclude disjoint shape keys only for known decode keys. Unknowns need measurement."""
    values = ast.literal_eval(key)
    for spec in cases.values():
        if kernel == "_fwd_grouped_kernel_stage1" and len(values) == 14:
            if values[:4] != (spec["Lk"], spec["Lv"], spec["q_heads"] // spec["kv_heads"], spec["page_size"]):
                continue
        elif kernel == "_fwd_kernel_stage2" and len(values) == 8 and values[0] != spec["Lv"]:
            continue
        return True
    return False


def merge_configs(before, incoming, cases):
    """Preserve existing keys. A conflicting winner becomes a *staged* whole-option replacement."""
    before = normalize_package(before)
    previous = config_groups(before)
    documents, changes = {}, []
    exports = {}
    additions = config_groups(incoming)
    for identity in sorted(previous.keys() | additions.keys()):
        kernel, device = identity
        export = f"{workspace.CONFIG_DIRECTORY}/{kernel}-device={device}.json"
        path, old = previous.get(identity, (export, {}))
        if Path(path).name == "config.json":
            path = export
        _, new = additions.get(identity, (None, {}))
        for key, options in new.items():
            if old.get(key) != options:
                changes.append(dict(kernel=kernel, device=device, key=key, before=old.get(key), after=options,
                                    affects_old=key in old or _may_affect(kernel, key, cases)))
        exports[identity] = {**old, **new}
        documents[path] = exports[identity]
    # Preserve existing aggregated exports for other consumers. Never introduce
    # new mirrors into a fresh package, or overwrite unrelated lookup keys.
    for path, data in before.items():
        if Path(path).name != "config.json":
            continue
        values = json.loads(data)["config"]
        for kernel, device in config_groups({path: data}):
            if kernel in values:
                values[kernel][device] = exports[kernel, device]
            else:
                values = exports[kernel, device]
        documents[path] = values
    result = {}
    for path, values in documents.items():
        obj = {"config": values}
        if path in before and json.loads(before[path]) == obj:
            result[path] = before[path]
        else:
            result[path] = (json.dumps(obj, ensure_ascii=False, indent=4) + "\n").encode()
    return result, changes


# Reject provenance left in a release, including comments. CUDA Graph replay is unrelated.
PROVENANCE = re.compile(
    r"(?i)\.pt\b|\bpt\b|\.xlsx?\b|\bexcel\b|tritonx|RECORDED_CASES|\bstep_(?:\d+|\{)|"
    r"\brecordings?\b|\brecorded (?:cases?|steps?|inputs?|dumps?)\b|\.triton-cache|TRITON_DUMP_DIR|"
    r"profile-manifest\.json|\binputs[/\\]|torch\.load\s*\("
)


def validate_package(files, stem, entry, reference=None, forbidden=()):
    names = main_files(stem)
    if not all(name in files for name in names):
        raise ValueError("Incomplete operator package")
    for name, data in files.items():
        text = data.decode("utf-8-sig")
        if PROVENANCE.search(text) or any(value and value in text for value in forbidden):
            raise ValueError(f"Unexpected input provenance in {name}")
        if name.endswith(".py"):
            compile(data, name, "exec")
            if workspace.normalize_config_loader(data) != data:
                raise ValueError(f"Expected {workspace.CONFIG_DIRECTORY}/ configuration loader in {name}")
            for module, _, relative in _imports(data):
                if relative and module + ".py" not in files:
                    raise ValueError(f"Missing local module {module} imported by {name}")
        elif not name.startswith(f"{workspace.CONFIG_DIRECTORY}/") or set(json.loads(data)) != {"config"}:
            raise ValueError(f"Unexpected file or metadata in {name}")
    api = _api(files[names[0]])
    if entry not in api or reference and api[entry] != _api(reference).get(entry):
        raise ValueError(f"Public entry signature changed: {entry}")
    configs = snapshot_configs(files)
    for name in configs:
        if Path(name).name == "config.json":
            continue
        if not workspace.CONFIG_EXPORT.fullmatch(Path(name).name) or len(Path(name).parts) not in (2, 3):
            raise ValueError(f"Config path not recognized by inference loader: {name}")
    groups = config_groups(configs)
    if any(Path(name).name == "config.json" for name, _ in groups.values()):
        raise ValueError("Missing native device export for aggregate config")
    return groups
