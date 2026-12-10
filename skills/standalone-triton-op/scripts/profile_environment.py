"""Collect the selected device and runtime identity from a profiling replay."""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


IR_SUFFIXES = {".amdgcn", ".ttgir", ".llir", ".ttir", ".ttlir"}


def _compiled_ir(cache: Path) -> list[Path]:
    paths = sorted(path for path in cache.rglob("*") if path.suffix in IR_SUFFIXES
                   and not path.is_symlink() and path.is_file())
    if not paths:
        raise ValueError(f"No Triton compiler IR in this run's cache: {cache}")
    return paths


def _compiled_kernels(paths: list[Path]) -> list[str]:
    return sorted({path.stem for path in paths if path.suffix == ".amdgcn"})


def _destination(output: Path, name: str, prefix: str) -> Path:
    target = output / name
    index = 0
    while target.exists() or target.is_symlink():
        index += 1
        target = output / f"{prefix}-{index}-{name}"
    return target


def _copy_ir(cache: Path, output: Path, paths: list[Path]) -> None:
    for path in paths:
        if not path.resolve().is_relative_to(cache.resolve()):
            raise ValueError(f"Compiler IR is outside this run's cache: {path}")
        target = _destination(output, path.name, path.parent.name)
        shutil.copyfile(path, target)
        print(f"Triton IR {path} -> {target}")


def collect_traces(cache: Path, root: Path, output: Path) -> None:
    started = (cache / "xprof-start").stat().st_mtime_ns
    for path in sorted(root.glob("*.perf")):
        if not path.is_symlink() and path.is_file() and path.stat().st_mtime_ns >= started:
            target = _destination(output, path.name, "cwd")
            shutil.move(path, target)


def collect_native_profile(cache: Path, root: Path, output: Path | None = None) -> None:
    """Collect fresh cached IR and traces from an ordinary standalone replay."""
    output = output if output is not None else root / "output"
    paths = _compiled_ir(cache)
    kernels = _compiled_kernels(paths)
    _copy_ir(cache, output, paths)
    collect_traces(cache, root, output)
    (output / "compiled-kernels.json").write_text(json.dumps({"schema_version": 1, "kernels": kernels}, indent=2) + "\n",
                                                  encoding="utf-8")


def _export_arguments(help_text, kernel, device, destination):
    short_format = re.search(r"(?<![\w-])-f(?![\w-])", help_text)
    if short_format or "--format" in help_text:
        format_flag = "-f" if short_format else "--format"
        arguments = ["-k", kernel, format_flag, "config,path", "-o", str(destination)]
        if "--device" in help_text:
            arguments.extend(["--device", device])
        return arguments
    return ["--kernel", kernel, "--device", device, "--output-dir", str(destination), "-f", "config,path"]


def export_benchmark_winners(cache: Path, output: Path, kernels: list[str]) -> None:
    """Save the tuned winners before optional xprof sampling."""
    config_directory = output / "configs"
    config_directory.mkdir()
    export = ["opt_config_cli", "export"]
    help_result = subprocess.run([*export, "--help"], capture_output=True, text=True, errors="replace")
    help_text = help_result.stdout + help_result.stderr
    for kernel in dict.fromkeys(kernels):
        if not re.fullmatch(r"[a-zA-Z_]\w*", kernel, re.ASCII):
            raise ValueError(f"Invalid tuned kernel name: {kernel!r}")
        entries = cache / "configs" / kernel
        devices = {path.relative_to(entries).parts[0] for path in entries.glob("*/**/config.json") if path.is_file()}
        if len(devices) != 1:
            raise ValueError(f"Expected a single winner device for {kernel}, found {sorted(devices)}")
        device = next(iter(devices))
        with tempfile.TemporaryDirectory(prefix="profile-export-") as temporary:
            scratch = Path(temporary)
            subprocess.run([*export, *_export_arguments(help_text, kernel, device, scratch)], check=True)
            files = [path for path in scratch.rglob("*.json") if "cache" not in path.relative_to(scratch).parts]
            if len(files) != 1:
                raise ValueError(f"Expected one Hcutune winner export for {kernel}, found {len(files)}")
            config = config_directory / f"{kernel}-device={device}.json"
            shutil.copyfile(files[0], config)


def collect_tuned_profile(cache: Path, root: Path, output: Path) -> None:
    cache = cache.resolve()
    winners = sorted((root / "output" / "configs").glob("*.json"))
    if not winners:
        raise ValueError("No exported winners from the benchmark")
    for config in winners:
        document = json.loads(config.read_bytes())
        paths = document.get("paths", document.get("path")) if isinstance(document, dict) else None
        if not isinstance(paths, dict) or not paths:
            raise ValueError(f"Hcutune did not export a winner path in {config.name}")
        for value in dict.fromkeys(paths.values()):
            winner = (cache / value).resolve()
            if winner == cache or not winner.is_relative_to(cache):
                raise ValueError(f"Winner path is outside this run's cache: {winner}")
            _copy_ir(cache, output, _compiled_ir(winner))
    collect_traces(cache, root, output)


def publish_profile(stage: Path, output: Path) -> None:
    """Append one complete profiling stage to a benchmark without overwriting it."""
    entries = sorted(stage.iterdir())
    for entry in entries:
        target = output / entry.name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Profiling would overwrite {target}")
    published = []
    try:
        for entry in entries:
            entry.rename(output / entry.name)
            published.append(entry)
    except OSError:
        for entry in reversed(published):
            (output / entry.name).rename(entry)
        raise


def write_profile_environment(destination: Path, *, extra: dict | None = None) -> None:
    import torch
    import triton

    selected = torch.cuda.current_device()
    device = torch.cuda.get_device_properties(selected)
    target = triton.runtime.driver.active.get_current_target()
    metadata = {
        "device": {
            "arch": str(target.arch),
            "compute_units": device.multi_processor_count,
            "name": device.name,
            "index": selected,
            "warp_size": target.warp_size,
        },
        "runtime": {
            "backend": target.backend,
            "hip": torch.version.hip,
            "os": platform.system(),
            "os_release": platform.release(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
        },
    }
    if extra:
        metadata["extra"] = extra
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("native-kernels", "collect-native", "collect-tuned", "export-benchmark", "publish-profile"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", nargs="?", type=Path, default=Path("output"))
    parser.add_argument("kernels", nargs="?")
    arguments = parser.parse_args()
    try:
        if arguments.command == "native-kernels":
            kernels = _compiled_kernels(_compiled_ir(arguments.cache))
            if not kernels:
                raise ValueError("No AMDGCN kernel code in this run's Triton cache")
            print(",".join(kernels))
        elif arguments.command == "collect-native":
            collect_native_profile(arguments.cache, Path.cwd(), arguments.output)
        elif arguments.command == "collect-tuned":
            collect_tuned_profile(arguments.cache, Path.cwd(), arguments.output)
        elif arguments.command == "export-benchmark":
            export_benchmark_winners(arguments.cache, arguments.output, (arguments.kernels or "").split(","))
        else:
            publish_profile(arguments.cache, arguments.output)
    except (OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Cannot collect native profiling artifacts: {error}\n")
