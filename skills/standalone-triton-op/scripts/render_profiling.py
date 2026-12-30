"""Render tracked profiling templates and prepare a sealed single-PT baseline."""

from __future__ import annotations

import argparse
import json
import keyword
import re
import shlex
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import profile_workspace as workspace


SCRIPTS = Path(__file__).resolve().parent
TEMPLATES = SCRIPTS.parent / "assets" / "profiling"
COLLECTOR = "collect_profile_artifacts.py"
HELPERS = ("profile_workspace.py", "profile_environment.py", "inspect_kernel_inputs.py")
# Used by the outer builder only. Keep the sealed replay and its manifest unchanged.
PEAK_HELPERS = ("hardware_peaks.py", "hbm_peaks.py", "compute_peaks.py")
GENERATED = ("prof.py", "prof.sh", *HELPERS)
IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")


def _identifier(value: str) -> bool:
    return bool(IDENTIFIER.fullmatch(value)) and not keyword.iskeyword(value)


def _environment(assignments):
    values = {}
    for assignment in assignments:
        name, equals, value = assignment.partition("=")
        if not equals or not IDENTIFIER.fullmatch(name) or any(char in value for char in "\x00\r\n"):
            raise ValueError(f"Expected a one-line NAME=VALUE profiling assignment: {assignment!r}")
        values[name] = value
    return values


def _scripts(tune_module, entry, fixed_module, full_capture, environment):
    modules = (tune_module,) if fixed_module is None else (tune_module, fixed_module)
    if not all(_identifier(part) for module in modules for part in module.split(".")) or not _identifier(entry):
        raise ValueError("Use Python module paths for profiling modules and a Python identifier for --entry")
    exports = [f"export {name}={shlex.quote(value)}" for name, value in environment.items()]
    python = (TEMPLATES / "prof.py.in").read_text(encoding="utf-8")
    shell = (TEMPLATES / "prof.sh").read_text(encoding="utf-8")
    mode = "native" if fixed_module is not None else "tuned"
    dispatch = "all" if full_capture else "filtered"
    return {
        "prof.py": python.replace("@PROFILE_MODULE@", fixed_module or tune_module).replace("@ENTRY@", entry).encode("utf-8"),
        "prof.sh": shell.replace("# @PROFILE_ENV_EXPORTS@\n", "".join(line + "\n" for line in exports))
        .replace("@PROFILE_MODE@", mode).replace("@DISPATCH_MODE@", dispatch).encode("utf-8"),
    }


def _install(files, replace):
    """Preflight all managed files before updating an existing extraction."""
    changes = []
    for path, data in files.items():
        exists = workspace._exists(path)
        if exists and workspace._regular_file(path.parent, path.name).read_bytes() == data:
            continue
        if exists and not replace:
            raise FileExistsError(f"Use --replace to update the existing template: {path}")
        changes.append((path, data, exists))
    for path, data, exists in changes:
        workspace._write(path, data, replace=exists)


def render(directory: Path, *, tune_module: str, entry: str, fixed_module=None, full_capture=False,
           environment=(), replace=False) -> None:
    """Write prof.py and prof.sh in an unsealed directory."""
    scripts = _scripts(tune_module, entry, fixed_module, full_capture, _environment(environment))
    if workspace._exists(directory / workspace.MANIFEST):
        raise ValueError("Prepare a fresh baseline to change sealed profiling scripts")
    directory.mkdir(parents=True, exist_ok=True)
    workspace._directory(directory)
    _install({directory / name: data for name, data in scripts.items()}, replace)


def install_builder(directory: Path, *, stem, operator, entry, case_source, code=(), runtime=(),
                    environment=(), full_capture=False, replace=False):
    """Install a self-contained prof_<stem>.py and its templates in an extraction."""
    import profile_cases

    directory = workspace._directory(directory.resolve())
    if workspace._exists(directory / workspace.MANIFEST):
        raise ValueError("Install the builder in an unsealed extraction, not a profiling baseline")
    if not _identifier(stem) or not _identifier(entry) or not operator.strip():
        raise ValueError("Expected an operator name and Python identifiers for --stem and --entry")
    if case_source not in ("pt", "excel", "synthetic"):
        raise ValueError("Choose pt, excel or synthetic for --case-source")
    templates = directory / "profiling_templates"
    if workspace._exists(templates / workspace.MANIFEST):
        raise ValueError("Cannot update sealed profiling templates")
    workspace._regular_file(templates, COLLECTOR)
    code = list(dict.fromkeys([f"{stem}.py", f"tune_{stem}.py", *code]))
    runtime = list(dict.fromkeys([f"bench_{stem}.py", "requirements.txt", *runtime]))
    for name in code + runtime:
        parts = workspace._required_parts(name)
        if (parts[0].lower() in ("profiling_templates", "dump_dir", "inputs")
                or name.lower().endswith(".pt") or name in (*GENERATED, COLLECTOR, f"prof_{stem}.py")):
            raise ValueError(f"Unexpected source or runtime file: {name}")
        workspace._regular_file(directory, name)
    if set(code) & set(runtime):
        raise ValueError("Declare each file as either code or runtime")
    workspace.config_directory([*code, *runtime])
    workspace._check_config_roots(directory)
    if workspace.config_directory(code):
        raise ValueError("Declare configuration JSON files using --runtime instead of --code")
    env = _environment(environment)
    cases, defaults = profile_cases.catalog(directory, stem, env)
    bindings = profile_cases.bind_recordings(directory, entry, cases, defaults) if case_source == "pt" else {}
    config = {"stem": stem, "entry": entry, "operator": operator, "case_source": case_source,
              "code": code, "runtime": runtime, "templates": [*GENERATED, COLLECTOR],
              "environment": env, "bindings": bindings}

    scripts = _scripts(f"tune_{stem}", entry, None, full_capture, env)
    _install({
        directory / f"prof_{stem}.py": (SCRIPTS / "profile_cases.py").read_bytes(),
        templates / "builder.json": workspace._json_bytes(config),
        templates / "capture_case.py": (TEMPLATES / "capture_case.py").read_bytes(),
        **{templates / name: (SCRIPTS / name).read_bytes() for name in (*HELPERS, *PEAK_HELPERS)},
        **{templates / name: data for name, data in scripts.items()},
    }, replace)


def prepare(source: Path, destination: Path, *, tune_module: str, fixed_module=None, frozen_configs=None,
            verified_configs=None, full_capture=False, environment=(),
            operator=None, entry=None, pt=None, code=(), runtime=(), input_shapes=None) -> dict:
    """Prepare a new Git-backed baseline from a raw directory or verified sealed worktree."""
    source = workspace._directory(source)
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Prepare the new baseline outside the source directory")
    sealed = workspace._exists(source / workspace.MANIFEST)
    if sealed and (operator is not None or entry is not None or pt is not None or code or runtime or input_shapes is not None):
        raise ValueError("Use the sealed source inventory without --operator, --entry, --pt, --code, --runtime or --input-shapes")
    if not sealed and not (operator and entry and pt and code):
        raise ValueError("A raw directory requires --operator, --entry, --pt and at least one --code path")
    if fixed_module is not None and frozen_configs is None:
        raise ValueError("The standalone profiling entry requires copied configuration exports")
    if fixed_module is not None and not all(_identifier(part) for part in fixed_module.split(".")):
        raise ValueError("Use a Python module path for the fixed entry")
    package = (fixed_module or "").split(".")[:-1]
    target_directory = "/".join([*package, workspace.CONFIG_DIRECTORY])
    workspace._required_parts(target_directory)
    snapshot = workspace.snapshot_config_files(Path(frozen_configs)) if frozen_configs is not None else {}
    copied = {f"{target_directory}/{name}": data for name, data in snapshot.items()}
    if verified_configs is not None:
        export = workspace.exported_config_directory(source)
        observed = [{"path": f"output/{export.name}/{name}", "sha256": workspace._sha256(data)}
                    for name, data in snapshot.items()]
        if not observed or observed != verified_configs:
            raise ValueError("Copied configurations differ from the verified autotune winners in output/configs/")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with workspace._exclusive(destination.with_name(f".{destination.name}.prepare.lock")):
        if workspace._exists(destination):
            raise FileExistsError(f"Baseline destination already exists: {destination}")
        with workspace._stage_candidate(destination.parent) as staging:
            staged = staging / "baseline"
            old_config_directory = None
            preserve_native = False
            if sealed:
                original = workspace.copy_baseline(source, staged, standalone=True)
                operator, entry, pt = (original[field] for field in ("operator", "entry", "pt_path"))
                code = [record["path"] for record in original["required_files"] if record["role"] == "code"]
                runtime = [record["path"] for record in original["required_files"] if record["role"] == "runtime"]
                input_shapes = original.get("input_shapes")
                old_config_directory = workspace.fixed_config_directory(original)
                if (old_config_directory and copied
                        and Path(frozen_configs).resolve() == (source / old_config_directory).resolve()):
                    if snapshot != workspace.snapshot_config_files(staged / old_config_directory):
                        raise ValueError("Native configuration snapshot differs from the sealed inventory")
                    preserve_native = workspace.normalize_config_directory(old_config_directory) == target_directory
                (staged / workspace.MANIFEST).unlink()
            else:
                if workspace._head(source) is not None:
                    raise ValueError("Seal the original Git workspace using its current inputs before preparing a new baseline")
                workspace._check_config_roots(source)
                # The required collector remains case-specific and supplies winner information.
                for relative in dict.fromkeys([*code, *runtime, pt, COLLECTOR]):
                    if relative in GENERATED:
                        continue
                    workspace._required_parts(relative)
                    target = staged / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(workspace._regular_file(source, relative), target)

            pt_path = PurePosixPath(pt)
            if pt_path.parent != PurePosixPath("inputs") or pt_path.suffix != ".pt":
                raise ValueError("The profiling runtime expects its selected PT under inputs/ as a .pt file")
            if set(code).intersection(GENERATED):
                raise ValueError("Generated profiling files must have the runtime role")
            workspace._regular_file(staged, COLLECTOR)
            current = workspace.config_directory([*code, *runtime])
            # A fresh export replaces the entire old tree, including files at matching paths.
            replacing = current if (copied or old_config_directory) and not preserve_native else None
            removed = {path for path in runtime if replacing and path.startswith(f"{replacing}/")}
            if old_config_directory == workspace.LEGACY_FIXED_CONFIG_DIRECTORY and "fixed_profile.py" in runtime:
                removed.add("fixed_profile.py")
            if workspace.config_directory(code):
                raise ValueError("A copied configuration cannot replace an operator source file")
            managed = set(GENERATED).union(removed, copied)
            before = {name: (staged / name).read_bytes() for name in managed if (staged / name).is_file()}
            for name in removed:
                (staged / name).unlink()
            parents = {parent for name in removed for parent in PurePosixPath(name).parents if parent.parts}
            for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
                directory = staged / parent
                if workspace._exists(directory) and not any(workspace._directory(directory).iterdir()):
                    directory.rmdir()
            runtime = [name for name in runtime if name not in removed]
            migrated = workspace._normalize_staged_configs(staged, code, runtime)
            runtime = [workspace.normalize_config_path(name) for name in runtime]
            if not preserve_native:
                for name, data in copied.items():
                    target = staged / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            render(staged, tune_module=tune_module, entry=entry, fixed_module=fixed_module,
                   full_capture=full_capture, environment=environment, replace=True)
            for name in HELPERS:
                shutil.copyfile(SCRIPTS / name, staged / name)
            after = {name: (staged / name).read_bytes() for name in managed if (staged / name).is_file()}
            changed = migrated | {name for name in managed if before.get(name) != after.get(name)}
            if sealed:
                workspace._set_git_excludes(staged)
                if changed:
                    workspace._commit_sources(staged, sorted(changed), "Update shared profiling runtime")
            manifest = workspace.seal(
                staged, operator=operator, entry=entry, pt=pt, code=code,
                runtime=list(dict.fromkeys([*runtime, *GENERATED, COLLECTOR, *copied])),
                input_shapes=input_shapes, fixed_config_dir=target_directory if copied else None,
            )
            workspace.load_verified(staged)
            if copied and workspace.snapshot_config_files(staged / target_directory) != snapshot:
                raise ValueError("Published configuration tree differs from the selected exports")
            if workspace._exists(destination):
                raise FileExistsError(f"Baseline destination already exists: {destination}")
            staged.rename(destination)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    renderer = commands.add_parser("render", help="render scripts into an unsealed template directory")
    renderer.add_argument("directory", type=Path)
    renderer.add_argument("--entry", required=True)
    renderer.add_argument("--replace", action="store_true")
    package = commands.add_parser("builder", help="install prof_<stem>.py in an extracted operator package")
    package.add_argument("directory", type=Path)
    package.add_argument("--stem", required=True)
    package.add_argument("--operator", required=True)
    package.add_argument("--entry", required=True)
    package.add_argument("--case-source", choices=("pt", "excel", "synthetic"), required=True)
    package.add_argument("--code", action="append", default=[], help="additional operator module")
    package.add_argument("--runtime", action="append", default=[], help="additional runtime file")
    package.add_argument("--replace", action="store_true")
    builder = commands.add_parser("prepare", help="publish a new sealed baseline with tracked profiling scripts")
    builder.add_argument("source", type=Path)
    builder.add_argument("destination", type=Path)
    builder.add_argument("--operator")
    builder.add_argument("--entry")
    builder.add_argument("--pt")
    builder.add_argument("--code", action="append", default=[])
    builder.add_argument("--runtime", action="append", default=[])
    builder.add_argument("--input-shapes", type=Path)
    builder.add_argument("--fixed-module")
    builder.add_argument("--frozen-configs", type=Path)
    for command in (renderer, builder):
        command.add_argument("--tune-module", required=True)
    for command in (renderer, builder, package):
        command.add_argument("--env", action="append", default=[], help="profiling environment NAME=VALUE")
        command.add_argument("--full-capture", action="store_true", help="capture all xprof dispatches")
    args = parser.parse_args()

    try:
        if args.command == "render":
            render(args.directory, tune_module=args.tune_module, entry=args.entry, environment=args.env,
                   full_capture=args.full_capture, replace=args.replace)
        elif args.command == "builder":
            install_builder(args.directory, stem=args.stem, operator=args.operator, entry=args.entry,
                            case_source=args.case_source, code=args.code, runtime=args.runtime,
                            environment=args.env, full_capture=args.full_capture, replace=args.replace)
        else:
            manifest = prepare(
                args.source, args.destination, tune_module=args.tune_module, environment=args.env,
                fixed_module=args.fixed_module, frozen_configs=args.frozen_configs, full_capture=args.full_capture,
                operator=args.operator, entry=args.entry, pt=args.pt, code=args.code, runtime=args.runtime,
                input_shapes=json.loads(args.input_shapes.read_bytes()) if args.input_shapes else None,
            )
            print(json.dumps(manifest, sort_keys=True))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
