"""Build and run one standalone profiling workspace from a named benchmark case."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "profiling_templates"
if __name__ == "__main__":
    sys.path.insert(0, str(TEMPLATES))

import profile_workspace as workspace
from inspect_kernel_inputs import read_pt


def catalog(root, stem, environment):
    """Ask the bench for its live CASES before importing any GPU dependencies."""
    command = [sys.executable, "-B", "-X", "utf8", f"bench_{stem}.py", "--list-cases", "--json"]
    data = subprocess.check_output(command, cwd=root, env={**os.environ, **environment})
    try:
        result = json.loads(data)
        cases, defaults = result["cases"], result["defaults"]
        if (not isinstance(cases, dict) or not cases or not isinstance(defaults, list)
                or not all(name.strip() and "\n" not in name and "\r" not in name for name in cases)
                or len(defaults) != len(set(defaults)) or not set(defaults) <= cases.keys()):
            raise ValueError
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"bench_{stem}.py --list-cases --json must export cases and default names") from error
    return cases, set(defaults)


def _spec_digest(spec):
    return workspace._sha256(workspace._json_bytes(spec))


def _pt_name(name, entry):
    if not isinstance(name, str) or not re.fullmatch(re.escape(entry) + r"-[0-9a-fA-F]+\.pt", name):
        raise ValueError(f"Expected an exact {entry}-<hash>.pt basename, got {name!r}")
    return name


def bind_recordings(root, entry, cases, defaults):
    """Resolve the final benchmark names once, without inferring a PT from its shape."""
    report = json.loads(workspace._regular_file(root, "input_shapes.json").read_bytes())
    if (not isinstance(report, dict) or report.get("function", entry) != entry
            or not isinstance(report.get("selected_cases"), list) or not report["selected_cases"]):
        raise ValueError(f"Expected input_shapes.json with selected_cases for {entry}")
    bindings = {}
    sources = set()
    for item in report["selected_cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each selected case must provide a name and a source PT")
        name = item.get("bench_name", item.get("name"))
        if not isinstance(name, str) or name not in defaults or name in bindings:
            raise ValueError(f"Unknown or ambiguous PT binding for bench case {name!r}")
        filename = _pt_name(item.get("source"), entry)
        if filename.casefold() in sources:
            raise ValueError(f"Duplicate source PT: {filename}")
        sources.add(filename.casefold())
        path = workspace._regular_file(root, f"dump_dir/inputs/{filename}")
        if read_pt(path, metadata_only=True)[0] != entry:
            raise ValueError(f"Expected {entry} in {path}")
        bindings[name] = {"source": filename, "pt_sha256": workspace._file_sha256(path),
                          "spec_sha256": _spec_digest(cases[name])}
    if missing := defaults - bindings.keys():
        raise ValueError(f"Missing recorded PT bindings for {sorted(missing)}")
    return bindings


def _capture(root, config, name):
    # Discard anything the bench, tuner or verifier writes apart from the selected PT.
    scratch = root.parent / "capture"
    shutil.copytree(root, scratch)
    cache = root.parent / "capture-cache"
    cache.mkdir()
    env = {**os.environ, **config["environment"], "TRITON_DUMP_DIR": str(scratch),
           "TRITON_CACHE_DIR": str(cache), "TRITON_HCUTUNE": "1"}
    command = [sys.executable, "-B", str(TEMPLATES / "capture_case.py"),
               str(scratch), config["stem"], config["entry"], name]
    subprocess.run(command, cwd=scratch, env=env, check=True)
    inputs = workspace._directory(scratch / "inputs")
    paths = list(inputs.glob("*.pt"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one PT from case {name!r}")
    filename = _pt_name(paths[0].name, config["entry"])
    pt = workspace._regular_file(inputs, filename)
    digest = workspace._file_sha256(pt)
    # Release any tensors cached by the input factory before testing the replay.
    subprocess.run([*command, "--verify-replay"], cwd=scratch, env=env, check=True)
    if (list(inputs.glob("*.pt")) != [pt]
            or workspace._file_sha256(workspace._regular_file(inputs, filename)) != digest):
        raise ValueError("Verifying replay changed the captured PT")
    (root / "inputs").mkdir()
    return pt.rename(root / "inputs" / filename)


def _prepare_input(root, config, name, spec, is_default):
    binding = config["bindings"].get(name)
    if binding is None:
        if is_default and config["case_source"] == "pt":
            raise ValueError(f"Missing original PT binding for {name!r}. Regenerate the builder.")
        return _capture(root, config, name)
    if not is_default or _spec_digest(spec) != binding["spec_sha256"]:
        raise ValueError(f"PT-bound case {name!r} changed. Regenerate its binding or add a new CUSTOM_CASE.")
    filename = _pt_name(binding["source"], config["entry"])
    original = workspace._regular_file(ROOT, f"dump_dir/inputs/{filename}")
    target = root / "inputs" / filename
    target.parent.mkdir()
    shutil.copyfile(original, target)
    if workspace._file_sha256(target) != binding["pt_sha256"]:
        raise ValueError(f"Original PT changed for {name!r}: {filename}")
    return target


def _copy_files(root, config):
    """Migrate legacy extraction inputs only in the new profiling workspace."""
    for source, files in ((ROOT, config["code"] + config["runtime"]), (TEMPLATES, config["templates"])):
        for relative in files:
            workspace._required_parts(relative)
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(workspace._regular_file(source, relative), target)
    workspace._normalize_staged_configs(root, config["code"], config["runtime"])
    return {**config, "runtime": [workspace.normalize_config_path(path) for path in config["runtime"]]}


def _profile(root, config, pt, case):
    record = {**case, "pt": pt.name, "pt_sha256": workspace._file_sha256(pt)}
    workspace._write(root / "profile-case.json", workspace._json_bytes(record))
    manifest = workspace.seal(root, operator=config["operator"], entry=config["entry"],
                              pt=f"inputs/{pt.name}", code=config["code"],
                              runtime=[*config["runtime"], *config["templates"], "profile-case.json"])
    commit = workspace._head(root)
    subprocess.run([shutil.which("bash") or "bash", "prof.sh"], cwd=root, check=True)
    if (workspace.load_verified(root) != manifest or not commit
            or workspace._head(root) != commit):
        raise ValueError("Profiling changed the sealed baseline")
    workspace._git_inventory(root, commit, workspace._source_paths(manifest), "baseline")
    run = json.loads(workspace._regular_file(root, "output/profile-run.json").read_bytes())
    if run.get("manifest_sha256") != workspace._file_sha256(root / workspace.MANIFEST):
        raise ValueError("Missing a successful run for this profiling manifest")

    # Measure outside xprof and the operator's benchmark, before publishing either archive.
    import hardware_peaks

    report = hardware_peaks.collect(run, config["environment"])
    workspace._write(root / "output" / "hardware-peaks.json", workspace._json_bytes(report))
    archive = datetime.now().strftime("output_%Y%m%d%H%M%S.tar.gz")
    subprocess.run(["tar", "-czf", archive, "output"], cwd=root, check=True)


def build(parent, config, name, spec, is_default):
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with workspace._stage_candidate(parent) as stage:
        work = stage / "work"
        config = _copy_files(work, config)
        pt = _prepare_input(work, config, name, spec, is_default)
        destination = parent / pt.stem
        archive = parent / f"{pt.stem}.zip"
        with workspace._exclusive(parent / f".{pt.stem}.lock"):
            if workspace._exists(destination) or workspace._exists(archive):
                raise FileExistsError(f"Profile already exists for {pt.name}. Choose a different -o directory.")
            root = stage / pt.stem
            work.rename(root)
            case = {"name": name, "source": config["case_source"] if is_default else "custom",
                    "spec_sha256": _spec_digest(spec)}
            _profile(root, config, root / "inputs" / pt.name, case)
            packed = shutil.make_archive(str(root), "zip", root_dir=stage, base_dir=root.name)
            root.rename(destination)
            workspace._publish_file(Path(packed), archive)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--list-cases", action="store_true", help="list live benchmark case names")
    actions.add_argument("--case", action="append", metavar="NAME", help="profile exactly one named case")
    parser.add_argument("-o", "--output", type=Path, default=Path("profiling_dir"), help="parent directory")
    args = parser.parse_args()
    if args.case and len(args.case) != 1:
        parser.error("Specify --case exactly once")
    try:
        config = json.loads((TEMPLATES / "builder.json").read_bytes())
        cases, defaults = catalog(ROOT, config["stem"], config["environment"])
        if args.list_cases:
            print(*cases, sep="\n")
            return
        name = args.case[0]
        if name not in cases:
            parser.error(f"Unknown case {name!r}. Use --list-cases.")
        print(build(args.output, config, name, cases[name], name in defaults))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
