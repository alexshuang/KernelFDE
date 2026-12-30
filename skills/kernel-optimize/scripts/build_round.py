"""Build a KernelFDE optimization round from a sealed baseline and reviewed patches."""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
import tarfile
from zipfile import BadZipFile, ZipFile


SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parents[1] / "standalone-triton-op" / "scripts"))
import profile_workspace as workspace
from render_profiling import PEAK_HELPERS


INTEGRATION_CONTROL = "normalize-only-control"
OPTIMIZATION_LOG = "优化日志.md"


DECODE_MATRIX_README = """
## Decode 固定配置和数值校验

先固定当前热路径的 64-token tile、单 wave、matrix16 和 kpack2，对照 WPE2 与 WPE4。`64x2x4` 依次表示 `BLOCK_N`、`num_stages` 和 `waves_per_eu`。

```bash
cd candidates/fixed-profile-matrix
for cfg in 64x2x2 64x2x4 64x2x1 64x1x1 64x1x2 64x1x4; do
    KERNELFDE_GROUPED_PROFILE_CFG="$cfg" bash prof.sh || break
done
KERNELFDE_GROUPED_PROFILE_CFG=64x2x2 KERNELFDE_GROUPED_PROFILE_ROUTE=single bash prof.sh
cd ../..
```

每次采样使用新缓存并归档上一组 `output/` 和 `perf_out/`。从各自的 `output/configs/`、`profile-run.json` 和 LLVM IR 核对实际配置。单派发诊断只在目标 PT 的 shape 上切到 mode 0。默认轮次复测使用自动调优，包含验证 kernel、专用和回退路径各自的计时。

若 N64、单 stage 仍占 8 KiB LDS，在同一份 `candidates/full_opts` 依次显式运行 `64x1x2`、`32x1x2`、`64x1x4`、`32x1x4`。`half-page-n32` 提供半页实现，常规自动调优使用 N64，固定 N32 对照通过同时含半页和矩阵诊断的整合版开启。

回放校验分别检查整个录制 PT 与基线的 `O`、partial、LSE，另检查 NaN 尾槽、空行、混合散页、全散页和不足八行的尾组。FP32 reference 默认覆盖录制 PT 前八行及全部合成输入。

```bash
python3 check_decode_attention.py candidates/full_opts
KERNELFDE_GROUPED_PROFILE_CFG=64x2x4 python3 check_decode_attention.py candidates/fixed-profile-matrix
```
"""


@dataclass(frozen=True)
class Candidate:
    name: str
    proposal: str
    detail: str
    patch: Path
    mode: str = "native"
    prior_commit: str | None = None
    manual_origin: dict | None = None


def _text(record: dict, key: str) -> str:
    value = record.get(key)
    workspace._require_string(value, key)
    return value


def _read_spec(path: Path, *, phase1: bool = False, allow_empty: bool = False) -> tuple[str, list[Candidate], str | None]:
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict):
        raise ValueError("The round spec must be a JSON object")
    comparison = spec.get("comparison_run_id", "same-round") if phase1 else _text(spec, "comparison_run_id")
    if phase1 and comparison != "same-round":
        raise ValueError("Phase 1 requires same-round comparison")
    candidates = spec.get("candidates")
    if not isinstance(candidates, list) or (not candidates and not allow_empty):
        raise ValueError("The round spec must list at least one candidate")
    plans = []
    reserved = {"baseline", "full_opts", "final"} if phase1 else {"baseline", "full_opts"}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be a JSON object")
        name = _text(candidate, "name")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in reserved:
            raise ValueError(f"Invalid or reserved candidate name: {name}")
        workspace._parts(name)
        proposal = _text(candidate, "proposal_id")
        detail = _text(candidate, "text")
        patch_path = _text(candidate, "patch")
        patch = (path.parent / patch_path).resolve()
        if not patch.is_file():
            raise ValueError(f"Patch does not exist: {patch}")
        mode = candidate.get("mode", "native")
        if mode not in ("native", "tune") or (not phase1 and "mode" in candidate):
            raise ValueError("Use phase1 to choose native or tune explicitly")
        plans.append(Candidate(name, proposal, detail, patch, mode))
    if len({plan.name for plan in plans}) != len(plans):
        raise ValueError("Candidate names must be unique")
    proposals = [plan.proposal for plan in plans]
    combined = spec.get("combined_proposal_id")
    if not phase1 and len(plans) > 1:
        combined = _text(spec, "combined_proposal_id")
        proposals.append(combined)
    elif combined is not None:
        raise ValueError("Each round builds single candidates" if phase1 else "A combined proposal requires multiple candidates")
    if len(set(proposals)) != len(proposals):
        raise ValueError("Proposal IDs must be unique")
    return comparison, plans, combined


def _round_name(pt: str, stamp: str | None) -> str:
    stem = Path(pt).stem
    match = re.search(r"-([a-fA-F0-9]{8,64})$", stem)
    if stamp is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    elif not re.fullmatch(r"[0-9]{14}", stamp):
        raise ValueError("Expected a timestamp in YYYYMMDDHHMMSS format")
    datetime.strptime(stamp, "%Y%m%d%H%M%S")
    name = f"{match[1] if match else stem}-{stamp}"
    workspace._parts(name)
    return name


def _build_combined(baseline, candidates, plans, proposal, comparison, scratch):
    combined = candidates / "full_opts"
    workspace.clone(baseline, combined, proposal=proposal, comparison_run=comparison, shared_input=True)
    commits = []
    for plan in plans:
        source = candidates / plan.name
        bundle = scratch / "candidate.bundle"
        workspace._git(source, "bundle", "create", str(bundle), "HEAD")
        workspace._git(combined, "bundle", "unbundle", str(bundle))
        try:
            workspace._git(combined, "-c", "user.name=Kernel Profiling", "-c", "user.email=profiling@localhost",
                           "-c", "i18n.commitEncoding=UTF-8", "cherry-pick", workspace._head(source))
        except ValueError as error:
            raise ValueError(f"Cannot combine candidate {plan.name}: {error}") from error
        commits.append(workspace._head(combined))
        bundle.unlink()
    return workspace.package(baseline, combined), commits


def _patch_context(patch: bytes) -> bytes:
    """An explicit patch may have been authored against the unmigrated source."""
    if b"\n _CONFIG_DIR" not in patch:
        return patch
    lines = patch.splitlines(keepends=True)
    for index, line in enumerate(lines):
        # A leading space denotes unchanged context. Never rewrite an edit.
        if line.startswith(b" _CONFIG_DIR"):
            try:
                lines[index] = b" " + workspace.normalize_config_loader(line[1:])
            except SyntaxError:
                continue  # Multiline context is not a complete assignment.
    return b"".join(lines)


def _apply_candidate(baseline, candidate, plan, comparison, allowed):
    workspace.clone(baseline, candidate, proposal=plan.proposal, comparison_run=comparison, shared_input=True)
    if plan.prior_commit:
        workspace._git(candidate, "apply", "--3way", "--cached", "--", str(plan.patch))
    else:
        patch = _patch_context(plan.patch.read_bytes())
        workspace._git(candidate, "apply", "--cached", "-", stdin=patch)
    changed = workspace._git_paths(candidate, "diff", "--cached", "--no-renames", "--name-only", "-z", "--")
    if changed - allowed:
        raise ValueError(f"Patch for {plan.name} changes files outside the profiling manifest's allowed scope")
    if changed:
        workspace._git(candidate, "checkout-index", "--force", "--", *sorted(changed))
    message = plan.detail if plan.detail.startswith("优化详情：") else f"优化详情：{plan.detail}"
    return workspace.package(baseline, candidate, message=message)


def _commit_diff(source: Path, start: str, end: str, *, config_root=None) -> bytes:
    args = ("diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames")
    target = workspace.normalize_config_directory(config_root)
    if config_root != target:
        # Let Git rewrite only patch paths, preserving blobs, context and quoted filenames.
        changed = workspace._git_paths(source, *args, "--name-only", "-z", start, end, "--")
        others = sorted(name for name in changed if not name.startswith(f"{config_root}/"))
        code = workspace._git(source, *args, "--src-prefix=a/", "--dst-prefix=b/", start, end,
                              "--", *others).stdout if others else b""
        configs = workspace._git(source, *args, f"--relative={config_root}", f"--src-prefix=a/{target}/",
                                 f"--dst-prefix=b/{target}/", start, end, "--", f"{config_root}/").stdout
        return code + configs
    return workspace._git(source, *args, "--src-prefix=a/", "--dst-prefix=b/", start, end, "--").stdout


def _apply_manual_replay(baseline, case, plan, comparison, modules):
    manifest = workspace.clone(baseline, case, proposal=plan.proposal, comparison_run=comparison, shared_input=True)
    workspace._git(case, "apply", "--3way", "--index", "--", str(plan.patch))
    if not workspace._git(case, "diff", "--cached", "--name-only", "-z").stdout:
        raise ValueError("The new baseline already contains the replayed changes")
    workspace._git(case, "-c", "user.name=Kernel Profiling", "-c", "user.email=profiling@localhost",
                   "-c", "i18n.commitEncoding=UTF-8", "commit", "--quiet", "--cleanup=verbatim", "--file=-",
                   stdin=plan.detail.encode("utf-8"))
    head = workspace._head(case)
    files = workspace._manual_inventory(case, manifest, head)
    manifest["required_files"] = [*files, {"path": manifest["pt_path"], "role": "input_pt"}]
    if workspace._manual_mode(case, modules, manifest["entry"]) != plan.mode:
        raise ValueError("Replaying the manual changes changed the profiling entry mode")
    patch = _commit_diff(case, manifest["parent_git_commit"], head)
    manifest.update(git_commit=head, manual_replay=plan.prior_commit, manual_replay_mode=plan.mode,
                    changes_patch_sha256=workspace._sha256(patch), manual_origin=plan.manual_origin)
    manifest = workspace._materialize(case, manifest)
    workspace.check_build_collision(workspace.load_verified(baseline), manifest)
    workspace._write(case / workspace.PATCH, patch)
    return _record_manifest(case, manifest)


def _write_readme(root: Path, operator: str, candidates: dict) -> None:
    details = "\n".join(f"- `{name}` → `{value['manifest']['git_commit'][:12]}`" for name, value in candidates.items())
    round_command = "python3 run_round.py"
    decode_matrix = DECODE_MATRIX_README if operator == "decode_attention_fwd" and "fixed-profile-matrix" in candidates else ""
    combined = ""
    if "full_opts" in candidates:
        combined = """
## 回退 `full_opts` 中的一项优化

```bash
git -C candidates/full_opts log --oneline
git -C candidates/full_opts revert <SHA>
python3 baseline/profile_workspace.py package baseline candidates/full_opts
```

在 Git 中配置提交者后，将 `<SHA>` 替换为要回退的优化提交。打包命令刷新清单和 `changes.patch`。之后可以单独复测，也可以在下一轮复用这个实现。
"""
    else:
        round_command += " --all-candidates"
    readme = f"""# {operator} 优化复测

在 HCU 上使用 `unzip` 解压整个轮次 ZIP。候选通过相对软链接使用 `baseline/inputs/` 中的同一份 PT。

```bash
{round_command}
```

基线只跑 benchmark。默认只对 `full_opts` 跑 benchmark 和 profiling。加 `--all-candidates` 会测全部候选，也适用于没有 `full_opts` 的轮次。单独采样某个方案可进入其目录执行 `bash prof.sh`。XCompute metrics 和可用的派发耗时表在已采样方案的 `output/`，benchmark 结果在 `perf_out/`。

加 `--hbm-bandwidth` 会先采集一次连续读写带宽，再跑基线和候选。轮次根目录的 `hbm_bandwidth_*.json` 记录有效载荷 GB/s、时间、工作集和设备信息。XCompute 的 HBM 计数器由各方案的 profiling 提供。

脚本按 `benchmark,case,triton,speedup` 四列打印结果并写入 `candidates/optimize_summary_*.csv`。`case` 是方案目录名，`speedup` 是同一用例的基线耗时除以候选耗时。整轮运行会为需要本轮基线的候选自动关联基线运行 ID。

单个方案失败后会继续运行。错误写到 stderr，失败方案的耗时和加速比留空。基线失败时仍汇总成功候选的耗时。汇总完成后，脚本在轮次根目录生成 `{root.name}-return.tar.gz`，可直接回传整个归档。汇总和回传包均写出后，脚本返回 `0`。

## 候选提交

{details}

候选目录内的 `changes.patch` 包含相对本轮基线的修改。回传时一并提供数值校验结果、`output/` 和 `perf_out/`。
{decode_matrix}{combined}"""
    (root / "README.md").write_text(readme, encoding="utf-8", newline="\n")


def build_round(base: Path, spec: Path, output_parent: Path, *, stamp: str | None = None) -> dict:
    """Generate and verify the round before publishing it and its archive."""
    comparison, plans, combined = _read_spec(spec)
    original = workspace.load_verified(base)
    output_parent = output_parent.resolve()
    if base.resolve() in (output_parent, *output_parent.parents):
        raise ValueError("The round output must be outside the input profiling workspace")
    output = output_parent / _round_name(original["pt_path"], stamp)
    archive = output.with_name(output.name + ".zip")
    with _phase_delivery(output_parent, output.name, original["operator"]) as root:
        baseline = root / "baseline"
        candidates = root / "candidates"
        base_manifest = workspace.copy_baseline(base, baseline, standalone=True)
        base_manifest = workspace.migrate_config_layout(baseline, base_manifest)
        allowed = set(workspace._source_paths(base_manifest))
        results = {}
        for plan in plans:
            manifest = _apply_candidate(baseline, candidates / plan.name, plan, comparison, allowed)
            results[plan.name] = {"manifest": manifest, "commits": [manifest["git_commit"]]}
        if combined is not None:
            manifest, commits = _build_combined(baseline, candidates, plans, combined, comparison, root.parent)
            results["full_opts"] = {"manifest": manifest, "commits": commits}
        shutil.copyfile(SCRIPTS / "run_round.py", root / "run_round.py")
        shutil.copyfile(SCRIPTS / "hbm_bandwidth.py", root / "hbm_bandwidth.py")
        if base_manifest["operator"] == "decode_attention_fwd" and "fixed-profile-matrix" in results:
            shutil.copyfile(SCRIPTS / "check_decode_attention.py", root / "check_decode_attention.py")
        _write_readme(root, base_manifest["operator"], results)
    return {"directory": str(output), "archive": str(archive), "baseline": base_manifest, "candidates": results}


def _read_object(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def _profile_source(source: Path, *, native: bool = False) -> tuple[dict, dict]:
    if not (source / workspace.MANIFEST).is_file() or not (source / "output/profile-run.json").is_file():
        if native:
            raise ValueError("Reusing the native baseline requires its sealed workspace and completed run metadata")
        raise ValueError("Phase 1 requires a sealed source and a complete autotune profiling return")
    manifest, digest = workspace._verified(source)
    fixed = workspace.fixed_config_directory(manifest)
    if native and not fixed:
        raise ValueError("Selected native profiling run is missing its input config snapshot")
    if not native and fixed and manifest.get("proposal_id") is None:
        raise ValueError("Phase 1 requires the original tuned return or a promoted final return")
    if workspace._head(source) is None:
        raise ValueError("Phase 1 requires a sealed Git baseline")
    workspace._git_baseline(source, manifest)
    run = _read_object(workspace._regular_file(source, "output/profile-run.json"))
    if (run.get("schema_version") != workspace.SCHEMA_VERSION or run.get("manifest_sha256") != digest
            or not re.fullmatch(r"[a-f0-9]{32}", str(run.get("run_id", "")))
            or any(run.get(key) != manifest[key] for key in workspace.IDENTITY_FIELDS
                   if key != "comparison_run_id" or manifest[key] != "same-round")):
        raise ValueError("The source profiling run does not match the sealed baseline")
    environment = run.get("environment")
    if not isinstance(environment, dict) or not all(isinstance(environment.get(key), dict) and environment[key]
                                                    for key in ("device", "runtime")):
        raise ValueError("The source profiling run is missing device and runtime metadata")
    configs = workspace._effective_configs(source)
    if (not native and not configs) or configs != run.get("effective_configs"):
        raise ValueError("Phase 1 requires current, verified autotune winners in output/configs/")
    return manifest, run


def _modules(source: Path, manifest: dict, settings: dict) -> tuple[str, str]:
    tune = settings.get("tune_module")
    if tune is None:
        script = ast.parse(workspace._regular_file(source, "prof.py").read_bytes())
        matches = {node.module for node in ast.walk(script)
                   if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                   and node.module.split(".")[-1].startswith("tune_")
                   and any(name.name == manifest["entry"] for name in node.names)}
        if len(matches) != 1:
            raise ValueError("Set tune_module in the Phase 1 spec to identify the tuned entry")
        tune = matches.pop()
    workspace._require_string(tune, "tune_module")
    package, _, stem = tune.rpartition(".")
    default_native = ".".join(part for part in (package, stem.removeprefix("tune_")) if part)
    native = settings.get("fixed_module", default_native)
    code = {file["path"] for file in manifest["required_files"] if file["role"] == "code"}
    for module in (native, tune):
        if (not isinstance(module, str) or not all(part.isidentifier() for part in module.split("."))
                or module.replace(".", "/") + ".py" not in code):
            raise ValueError(f"Entry module is missing from the source code inventory: {module!r}")
    if tune == native:
        raise ValueError("Native and tuned entry modules must be distinct")
    return tune, native


def _profile_exports(source: Path) -> list[str]:
    exports = []
    for line in workspace._regular_file(source, "prof.sh").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^export ([a-zA-Z_][a-zA-Z_0-9]*)=", line)
        if match is None or match[1].startswith(("TRITON_HCUTUNE", "KERNELFDE_")):
            continue
        if match[1] in {"TRITON_CACHE_DIR", "TRITON_PRINT_AUTOTUNING"}:
            continue
        assignment = shlex.split(line, comments=True)
        if len(assignment) != 2 or any(character in assignment[1] for character in ("$", "`")):
            raise ValueError(f"Cannot preserve dynamic profiling export {match[1]}")
        exports.append(assignment[1])
    return exports


def _record_manifest(case: Path, manifest: dict) -> dict:
    manifest["git_commit"] = workspace._head(case)
    workspace._write(case / workspace.MANIFEST, workspace._json_bytes(manifest), replace=True)
    return manifest


def _require_delivery_operator(record: object, source: str, operator: str) -> None:
    observed = record.get("operator") if isinstance(record, dict) else None
    workspace._require_string(observed, f"Operator in {source}")
    if observed != operator:
        raise ValueError(f"Output operator mismatch: {source} belongs to {observed!r}, incoming operator is {operator!r}")


def _check_output_operator(parent: Path, log: Path, operator: str) -> None:
    from optimization_log import _read_journal, _sidecar

    for journal_file in (log, _sidecar(log)):
        if workspace._exists(journal_file):
            workspace._regular_file(parent, journal_file.name)
    events, _ = _read_journal(log)
    if events:
        _require_delivery_operator(events[0], str(log), operator)

    manifests = (f"baseline/{workspace.MANIFEST}", f"final/{workspace.MANIFEST}")
    for delivery in sorted(parent.iterdir()):
        if delivery.is_dir():
            for relative in manifests:
                manifest = delivery / relative
                if workspace._exists(manifest):
                    record = _read_object(workspace._regular_file(delivery, relative))
                    _require_delivery_operator(record, str(manifest), operator)
        elif re.fullmatch(r".+-[0-9]{14}(?:-(?:candidates|final|round|return))?\.zip", delivery.name, re.I):
            try:
                with ZipFile(workspace._regular_file(parent, delivery.name)) as archive:
                    for member in archive.infolist():
                        relative = member.filename.partition("/")[2]
                        if member.filename in manifests or relative in manifests:
                            record = json.loads(archive.read(member))
                            _require_delivery_operator(record, f"{delivery}:{member.filename}", operator)
            except (BadZipFile, RuntimeError) as error:
                raise ValueError(f"Cannot read operator from round archive: {delivery}") from error
        elif re.fullmatch(r".+-[0-9]{14}-return\.tar\.gz", delivery.name, re.I):
            try:
                with tarfile.open(workspace._regular_file(parent, delivery.name), "r|gz") as archive:
                    for member in archive:
                        name = member.name.removeprefix("./")
                        if name not in manifests and name.partition("/")[2] not in manifests:
                            continue
                        source = f"{delivery}:{member.name}"
                        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
                            raise ValueError(f"Expected a regular manifest: {source}")
                        with archive.extractfile(member) as stream:
                            _require_delivery_operator(json.load(stream), source, operator)
                        break
            except (tarfile.TarError, EOFError) as error:
                raise ValueError(f"Cannot read operator from round archive: {delivery}") from error


@contextmanager
def _phase_delivery(parent: Path, name: str, operator: str):
    from optimization_log import _journal_lock

    output = parent / name
    archive = output.with_name(name + ".zip")
    log = parent / OPTIMIZATION_LOG
    # Serialize the ownership check and publication across stamps and journal writers.
    with _journal_lock(log):
        _check_output_operator(parent, log, operator)
        if workspace._exists(output) or workspace._exists(archive):
            raise FileExistsError(f"The round destination is already present: {output}")
        with workspace._stage_candidate(parent) as scratch:
            staged = scratch / name
            staged.mkdir()
            yield staged
            manifest = workspace._regular_file(staged, f"baseline/{workspace.MANIFEST}")
            _require_delivery_operator(_read_object(manifest), str(manifest), operator)
            staged_archive = workspace.archive_round(staged)
            if workspace._exists(output) or workspace._exists(archive):
                raise FileExistsError(f"The round destination was claimed during generation: {output}")
            staged.rename(output)
            try:
                workspace._publish_file(staged_archive, archive)
            except OSError:
                output.rename(staged)
                raise


def _write_phase(root: Path, descriptor: dict, checker: Path | None) -> None:
    for file in ("run_round.py", "hbm_bandwidth.py", "round_peaks.py"):
        shutil.copyfile(SCRIPTS / file, root / file)
    for file in (*PEAK_HELPERS, "profile_environment.py"):
        shutil.copyfile(Path(workspace.__file__).with_name(file), root / file)
    shutil.copyfile(SCRIPTS / "check_config_hits.py", root / "manual_config_hits.py")
    if checker is not None:
        shutil.copyfile(checker, root / "correctness_check.py")
        descriptor["checker"] = ["python", "correctness_check.py"]
    workspace._write(root / "round.json", workspace._json_bytes(descriptor))
    lines = [f"# {root.name}", "", "在 HCU 上解压整轮后运行 python3 run_round.py。", "",
             "基线和普通候选从原生入口使用上一轮 winner，调优候选使用本包内的配置列表。",
             "", *[f"- {name} ({mode})" for name, mode in descriptor["case_modes"].items()], ""]
    validation = ("轮次脚本会运行随包提供的数值校验。" if checker is not None
                  else "采样选择使用与本轮运行 ID 绑定的数值校验证据。")
    lines += ["本轮默认沿用设备架构、CU 数量及运行栈匹配的 hardware-peaks.json。缺失或不匹配时，"
              "在算子计时和采样后自动补测一次。回传的 round-results.json 记录峰值来源和文件摘要。",
              "加 --hbm-bandwidth 可在算子前额外测带宽。", validation,
              f"回传轮次目录内的 {root.name}-return.zip。", ""]
    if "integration" in descriptor:
        control = descriptor["integration"]["control"]
        lines += [f"运行 `python3 run_round.py -p 3`，采集集成基线、`{control}` 对照和通过数值校验的候选。", ""]
    elif descriptor.get("profile_baseline"):
        lines += ["通过数值校验的基线也会采样，候选范围由下方采样级别决定。", ""]
    if "manual_baseline" in descriptor:
        manual = descriptor["manual_baseline"]
        lines += [
            f"`baseline/` 源自用户指定的 `{manual['candidate']}` 提交 `{manual['git_commit'][:12]}`。",
            "独立手动采样的运行清单指向旧基线。本包只用新生成的运行、benchmark 和数值校验证据做晋级。",
            "这份 PT 在构建时已核对单 split 和对齐的连续页。手动版融合路径只写 O，校验器按此契约验证。", "",
        ]
    if descriptor.get("profile_variants"):
        variants = "、".join(f"`{name}`" for name in descriptor["profile_variants"])
        lines += [f"{variants} 的专用与回退路径使用同名 grouped stage 1 kernel，按派发 ID 分别核对。", ""]
    lines += ["先跑基线和所有候选的 benchmark，再按 `-p` 或 `--profile-level` 对通过数值校验的候选采样。",
              f"本包默认使用 `-p {descriptor.get('profile_level', 1)}`。", "",
              "- `-p 1` 采样耗时下降超过 3% 的第一名。",
              "- `-p 2` 采样所有耗时下降超过 3% 的候选。",
              "- `-p 3` 采样所有通过数值校验的候选。", ""]
    lines += ["手动调优时用 `cp -a baseline candidates/my-opt`，也可以复制已有候选。",
              "在副本中修改代码或 `configs/` 并提交。运行 `bash prof.sh` 可单独采样，",
              "回到轮次根目录运行 `python3 run_round.py` 会按最新提交登记并复测。", ""]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _tune_recipe(case, manifest, tune, exports, scratch):
    from render_profiling import render

    render(scratch, tune_module=tune, entry=manifest["entry"], environment=exports)
    scripts = ["prof.py", "prof.sh"]
    for name in scripts:
        shutil.copyfile(scratch / name, case / name)
    workspace._commit_sources(case, scripts, "Use autotune for this configuration experiment")
    return _record_manifest(case, workspace._materialize(case, manifest))


def _returned_round(root: Path) -> tuple[dict, list[str], dict, dict]:
    from run_round import rank_candidates, read_candidate_results

    descriptor, results, decisions = read_candidate_results(root, positive_only=True)
    if not all(key in descriptor for key in ("case_modes", "config_checks", "proposal_commits")):
        raise ValueError("The return needs verified benchmark and build-time configuration evidence")
    return descriptor, rank_candidates(decisions), decisions, results


def _returned_seed(ranked: list[str], results: dict) -> tuple[str | None, list[str]]:
    integration = results.get("integration_validation")
    if integration is not None and integration["status"] != "confirmed":
        return (integration["control"] if integration.get("control_usable") else None), []
    return (ranked[0] if ranked else "baseline"), ranked[1:]


def _manual_evidence(source: Path, descriptor: dict, name: str) -> dict:
    manual = descriptor["manual_candidates"][name]
    baseline_commit = descriptor["case_commits"]["baseline"]
    head = descriptor["case_commits"][name]
    copied = manual["source_commit"]

    def paths(start: str, end: str) -> set[str]:
        return workspace._git_paths(source, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", start, end, "--") - {".gitignore"}

    total = paths(baseline_commit, head)
    edited = paths(copied, head)
    return {**manual, "files_total": sorted(total), "files_manual": sorted(edited),
            "files_inherited": sorted((paths(baseline_commit, copied) & total) - edited)}


def _trusted_decode_pt(path: Path) -> dict:
    from inspect_kernel_inputs import integer_values, read_pt

    entry, args, raw = read_pt(path)
    if (entry != "decode_attention_fwd" or args.get("page_size") != 64
            or args.get("max_kv_splits") != 1):
        raise ValueError("The trusted decode baseline needs a page-64 single-split PT")

    def values(name):
        return integer_values(args[name], raw.get(name))

    slots, indptr, splits = (values(name) for name in ("kv_indices", "kv_indptr", "num_kv_splits"))
    pages = min(args["k_buffer"]["shape"][0], args["v_buffer"]["shape"][0])
    if (len(splits) != len(indptr) - 1 or any(split != 1 for split in splits)
            or indptr[0] != 0 or indptr[-1] != len(slots)):
        raise ValueError("The trusted decode baseline needs well-formed CSR and one split per row")
    tiles = 0
    for start, end in zip(indptr, indptr[1:]):
        if not 0 <= start <= end <= len(slots):
            raise ValueError("The trusted decode baseline has invalid CSR row bounds")
        for first in range(start, end, 64):
            count = min(64, end - first)
            slot = slots[first]
            if (slot < 0 or slot % 64 or slot // 64 >= pages
                    or slots[first:first + count] != list(range(slot, slot + count))):
                raise ValueError("The recorded PT violates the manual baseline's aligned linear-page contract")
            tiles += 1
    return {"rows": len(splits), "tiles": tiles, "page_size": 64}


def _manual_source(root: Path, selection: dict, return_name: str) -> tuple[Path, dict, dict, dict]:
    name, commit = selection["candidate"], selection["commit"]
    source = workspace._directory(root / "candidates" / name)
    baseline, baseline_digest = workspace._verified(root / "baseline")
    declared, declared_digest = workspace._declared(source)
    if declared_digest != baseline_digest:
        raise ValueError("The manual checkout's source manifest must match the original sealed baseline")
    if (workspace._head(source) != commit or workspace._git(
            source, "rev-list", "--parents", "-n", "1", commit
    ).stdout.decode().split() != [commit, baseline["git_commit"]]):
        raise ValueError("The pinned manual commit must be HEAD and a direct child of the returned baseline")
    code = {item["path"] for item in declared["required_files"] if item["role"] == "code"}
    changed = workspace._git_paths(source, "diff", "--no-renames", "--name-only", "-z",
                                   baseline["git_commit"], commit, "--")
    if not changed or changed - code:
        raise ValueError("The manual commit must only change the sealed operator sources")
    restored = []
    for relative in workspace._source_paths(declared):
        committed = workspace._git(source, "show", f"{commit}:{relative}").stdout
        if workspace._regular_file(source, relative).read_bytes() != committed:
            if relative in code or workspace._config_root(relative) or relative in {"prof.sh", "prof.py"}:
                raise ValueError(f"Cannot attribute the manual profile to the pinned source: {relative}")
            restored.append(relative)
    pt = workspace._required_file(source, declared, declared["pt_path"])
    if workspace._sha256(pt.read_bytes()) != baseline["pt_sha256"]:
        raise ValueError("The manual checkout does not contain the same recorded PT")
    route = _trusted_decode_pt(pt)
    run_path = "output/profile-run.json"
    run = _read_object(workspace._regular_file(source, run_path))
    if (run.get("manifest_sha256") != declared_digest or run.get("pt_sha256") != declared["pt_sha256"]
            or not re.fullmatch(r"[a-f0-9]{32}", str(run.get("run_id")))
            or not isinstance(run.get("environment", {}).get("device"), dict)):
        raise ValueError("The manual checkout has incomplete standalone profiling metadata")
    artifacts = [run_path, "output/dispatch_summary.csv", f"perf_out/{name}/{baseline['entry']}.csv"]
    evidence = {
        "candidate": name, "git_commit": commit, "baseline_commit": baseline["git_commit"], "return": return_name,
        "reported_run_id": run["run_id"], "reported_manifest_commit": declared["git_commit"],
        "evidence_status": "standalone-stale-manifest", "restored_runtime_files": sorted(restored),
        "trusted_pt": route, "files": {path: workspace._sha256(workspace._regular_file(source, path).read_bytes())
                                      for path in artifacts},
    }
    return source, declared, run, evidence


def _seal_manual_source(source: Path, destination: Path, declared: dict, commit: str) -> dict:
    destination.mkdir()
    bundle = destination.parent / "manual-baseline.bundle"
    workspace._git(source, "bundle", "create", str(bundle), "HEAD")
    workspace._git(destination, "init", "--quiet", "--template=")
    workspace._git(destination, "bundle", "unbundle", str(bundle))
    workspace._git(destination, "config", "--local", "core.autocrlf", "false")
    workspace._git(destination, "reset", "--mixed", "--quiet", commit)
    workspace._set_git_excludes(destination)
    for record in declared["required_files"]:
        relative = record["path"]
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if record["role"] == "input_pt":
            shutil.copyfile(workspace._required_file(source, declared, relative), target)
        else:
            target.write_bytes(workspace._git(destination, "show", f"{commit}:{relative}").stdout)
    ignore = workspace._git(destination, "show", f"{commit}:.gitignore", check=False)
    if ignore.returncode == 0:
        (destination / ".gitignore").write_bytes(ignore.stdout)
    manifest = workspace._materialize(destination, {**declared, "git_commit": commit})
    workspace._git_baseline(destination, manifest)
    workspace._write(destination / workspace.MANIFEST, workspace._json_bytes(manifest))
    return workspace.migrate_config_layout(destination, manifest)


def inspect_round(source: Path) -> dict:
    from round_input import input_kind, open_round_input

    with open_round_input(source) as root:
        kind = input_kind(root)
        if kind == "initial":
            manifest, run = _profile_source(root)
            return {"kind": "initial", "baseline": ".", "operator": manifest["operator"], "run_id": run["run_id"]}
        if kind == "final":
            from run_round import final_decision
            decision = final_decision(root)
            return {"kind": "final", "baseline": "final", "decision": decision}
        descriptor, ranked, decisions, results = _returned_round(root)
        seed, carried = _returned_seed(ranked, results)
        report = {"kind": kind, "round_id": descriptor["round_id"],
                  "baseline": f"candidates/{seed}" if seed not in (None, "baseline") else seed,
                  "carryover": carried, "decisions": decisions}
        if seed in descriptor.get("manual_candidates", {}) or seed in descriptor.get("manual_replays", {}):
            candidate = root / "candidates" / seed
            parent = descriptor["case_commits"]["baseline"]
            manifest, head = _verified_proposal(candidate, seed, descriptor, parent, workspace._verified(root / "baseline")[1])
            provenance = (_manual_evidence(candidate, descriptor, seed) if "manual" in manifest
                          else {"manual_origin": manifest["manual_origin"]})
            report["manual_winner"] = {**provenance, "baseline_commit": parent, "git_commit": head}
        if "integration_validation" in results:
            report["integration_validation"] = results["integration_validation"]
        return report


def _next_round_name(pt: str, explicit: str | None, previous: dict) -> str:
    name = _round_name(pt, explicit)
    if not previous:
        return name
    before = previous["round_id"].rsplit("-", 1)[-1]
    if name.rsplit("-", 1)[-1] > before:
        return name
    if explicit is not None:
        raise ValueError("The next round timestamp must be newer than the returned round")
    return _round_name(pt, (datetime.strptime(before, "%Y%m%d%H%M%S") + timedelta(seconds=1)).strftime("%Y%m%d%H%M%S"))


def _carried_candidates(incoming, previous, ranked, plans, round_id, scratch):
    baseline = incoming / "baseline"
    base_manifest, parent_digest = workspace._verified(baseline)
    base_head = workspace._git_baseline(baseline, base_manifest)
    names = {plan.name for plan in plans}
    for original in ranked:
        case = incoming / "candidates" / original
        manifest, proposal = _verified_proposal(case, original, previous, base_head, parent_digest)
        name = original
        while name in names:
            name = f"reuse-{name}"
        names.add(name)
        patch = scratch / f"reuse-{name}.patch"
        origin = manifest.get("manual_origin")
        if "manual" in manifest:
            origin = {**_manual_evidence(case, previous, original), "original_git_commit": proposal,
                      "original_baseline_commit": base_head, "original_round": previous["round_id"]}
        folder = workspace.fixed_config_directory(base_manifest) if origin is not None else None
        patch.write_bytes(_commit_diff(case, base_head, proposal, config_root=folder))
        detail = (f"重放手动候选 {original} 的完整改动（原提交 {proposal[:12]}）" if origin is not None else
                  workspace._git(case, "show", "-s", "--format=%B", "--encoding=UTF-8", proposal).stdout.decode().strip())
        yield Candidate(name, f"{round_id}-reuse-{name}", detail, patch, previous["case_modes"][original], proposal, origin)


def _build_integrated_baseline(incoming, previous, ranked, decisions, seed, baseline, round_id, scratch):
    seed_manifest = workspace.load_verified(seed)
    seed_commit = previous["case_commits"][ranked[0]]
    if seed_manifest["git_commit"] != seed_commit:
        raise ValueError("Preparing the integrated seed would change the measured winning commit")
    # Only migrate after verifying the measured HEAD. The reverse control
    # must restore this exact prepared tree, including the migrated loader.
    seed_manifest = workspace.migrate_config_layout(seed, seed_manifest)
    seed_commit = seed_manifest["git_commit"]
    original = incoming / "baseline"
    original_manifest, original_digest = workspace._verified(original)
    original_commit = workspace._git_baseline(original, original_manifest)
    allowed = {file["path"] for file in seed_manifest["required_files"] if file["role"] == "code"}
    combined = scratch / "integrated"
    workspace.clone(seed, combined, proposal=f"{round_id}-integrated", comparison_run="same-round")
    integrated = []
    for index, name in enumerate(ranked):
        source = incoming / "candidates" / name
        _, proposal = _verified_proposal(source, name, previous, original_commit, original_digest)
        files = workspace._git_paths(source, "diff", "--no-renames", "--name-only", "-z", original_commit, proposal, "--")
        if not files or files - allowed:
            raise ValueError(f"Cannot integrate {name}: changes must stay within the sealed source inventory")
        if index:
            bundle = scratch / "integration.bundle"
            try:
                workspace._git(source, "bundle", "create", str(bundle), "HEAD")
                workspace._git(combined, "bundle", "unbundle", str(bundle))
                workspace._git(combined, "-c", "user.name=Kernel Profiling", "-c", "user.email=profiling@localhost",
                               "-c", "i18n.commitEncoding=UTF-8", "cherry-pick", "-x", proposal)
            except ValueError as error:
                raise ValueError(f"Cannot integrate eligible candidate {name}: {error}") from error
            finally:
                bundle.unlink(missing_ok=True)
        integrated.append({"candidate": name, "original_commit": proposal,
                           "git_commit": workspace._head(combined), "run_id": decisions[name]["run_id"]})
    workspace.package(seed, combined)
    base_manifest = workspace.copy_baseline(combined, baseline, standalone=True)
    control_patch = scratch / "integration-control.patch"
    control_patch.write_bytes(workspace._git(combined, "diff", "--binary", "--full-index", "--no-ext-diff",
                                             "--no-textconv", base_manifest["git_commit"], seed_commit, "--").stdout)
    control = Candidate(INTEGRATION_CONTROL, f"{round_id}-integration-control",
                        "回退追加的集成提交并复测原晋级源码。", control_patch)
    return base_manifest, control, {
        "control": control.name, "commits": integrated, "seed_build_sha256": seed_manifest["build_sha256"],
    }


def build_next_round(source: Path, spec: Path, output_parent: Path, *, stamp: str | None = None,
                     merge_eligible: bool = False) -> dict:
    from check_config_hits import check_config_hits
    from render_profiling import prepare
    from round_input import input_kind, open_round_input
    from round_peaks import inherit_peaks

    comparison, plans, _ = _read_spec(spec, phase1=True, allow_empty=True)
    settings = _read_object(spec)
    manual_selection = settings.get("manual_baseline")
    manual_summary = settings.get("manual_promotion_summary")
    if manual_summary is not None:
        from optimization_log import _description

        if not isinstance(manual_summary, dict) or manual_summary.keys() != {"git_commit", "text"}:
            raise ValueError("manual_promotion_summary requires git_commit and text")
        _description(manual_summary["text"])
    if manual_selection is not None and (
        not isinstance(manual_selection, dict) or manual_selection.keys() != {"candidate", "commit"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", str(manual_selection["candidate"]))
        or not re.fullmatch(r"[a-f0-9]{40}", str(manual_selection["commit"]))
        or not isinstance(settings.get("checker"), str)
    ):
        raise ValueError("manual_baseline requires a candidate, pinned commit, and explicit correctness checker")
    profile_baseline = settings.get("profile_baseline", False)
    if type(profile_baseline) is not bool:
        raise ValueError("profile_baseline must be a boolean")
    level = settings.get("profile_level", 1)
    if type(level) is not int or level not in (1, 2, 3):
        raise ValueError("profile_level must be 1, 2 or 3")
    profile_variants = settings.get("profile_variants", {})
    if (not isinstance(profile_variants, dict) or profile_variants.keys() - {plan.name for plan in plans}
            or any(variant != "grouped-wide-v" for variant in profile_variants.values())):
        raise ValueError("profile_variants must map named spec candidates to a supported profiling variant")
    output_parent = output_parent.resolve()
    if source.is_dir() and output_parent.is_relative_to(source.resolve()):
        raise ValueError("The round output must be outside the input profiling workspace")
    with open_round_input(source) as incoming:
        kind = input_kind(incoming)
        previous = {}
        base = incoming
        carried = []
        ranked = []
        promotion = None
        integration = None
        manual_evidence = None
        native_seed = False
        if manual_selection is not None:
            if kind != "round" or merge_eligible:
                raise ValueError("A pinned manual baseline requires a round return and separate candidate patches")
            previous, _, _, _ = _returned_round(incoming)
            base, manifest, run, manual_evidence = _manual_source(incoming, manual_selection, source.name)
            native_seed = True
        elif kind in {"candidates", "round"}:
            previous, ranked, decisions, measurements = _returned_round(incoming)
            winner, carried = _returned_seed(ranked, measurements)
            if winner is None:
                raise ValueError(f"Integrated return has no usable control baseline: {measurements['integration_validation']}")
            base = incoming / "baseline" if winner == "baseline" else incoming / "candidates" / winner
            native_seed = previous["case_modes"][winner] == "native"
            winner_manifest = None
            if winner != "baseline":
                winner_manifest, _ = _verified_proposal(base, winner, previous, previous["case_commits"]["baseline"],
                                                       workspace._verified(incoming / "baseline")[1])
            if ranked and winner == ranked[0]:
                promotion = {
                    "round_id": previous["round_id"], "candidate": winner,
                    "baseline_commit": previous["case_commits"]["baseline"],
                    "git_commit": previous["case_commits"][winner],
                    "proposal_commit": previous["proposal_commits"][winner],
                    "return": source.name, "summary_csv": measurements.get("summary_csv"),
                    "summary_sha256": measurements.get("summary_sha256"),
                    "decision": decisions[winner],
                }
                if winner in previous.get("manual_candidates", {}):
                    promotion["manual"] = _manual_evidence(base, previous, winner)
                elif winner_manifest and "manual_origin" in winner_manifest:
                    promotion["manual_origin"] = winner_manifest["manual_origin"]
        if manual_summary is not None and (promotion is None or not {"manual", "manual_origin"} & promotion.keys()
                                           or manual_summary["git_commit"] != promotion["git_commit"]):
            raise ValueError("The manual promotion summary must identify the measured winning HEAD")
        if merge_eligible:
            if promotion is None or len(ranked) < 2 or any(previous["case_modes"][name] != "native" for name in ranked):
                raise ValueError("--merge-eligible requires at least two eligible native candidates from a verified return")
            if any(name in previous.get("manual_candidates", {}) or name in previous.get("manual_replays", {})
                   for name in ranked):
                raise ValueError("Use the standard rolling workflow to promote and replay manual candidates")
            carried = []
        if kind == "final":
            from run_round import final_decision
            decision = final_decision(incoming)
            if not decision["eligible"]:
                raise ValueError(f"Final cannot become the next baseline: {decision}")
            previous = _read_object(incoming / "round.json")
            base = incoming / "final"
        if manual_evidence is None:
            manifest, run = _profile_source(base, native=native_seed)
        tune, native = _modules(base, manifest, {**previous, **settings})
        exports = _profile_exports(base)
        device = run["environment"]["device"]
        checker_setting = settings.get("checker")
        checker = ((spec.parent / checker_setting).resolve() if isinstance(checker_setting, str)
                   else incoming / "correctness_check.py" if previous.get("checker") else None)
        if (checker_setting is not None and not isinstance(checker_setting, str)) or (
                checker is not None and not checker.is_file()):
            raise ValueError("checker must name a Python validation script")
        round_id = _next_round_name(manifest["pt_path"], stamp, previous)
        name = round_id
        native_configs = workspace.fixed_config_directory(manifest) if native_seed else None
        with _phase_delivery(output_parent, name, manifest["operator"]) as staged:
            baseline = staged / "baseline"
            seed = staged.parent / "measured-winner" if merge_eligible else baseline
            if manual_evidence is not None:
                base_manifest = _seal_manual_source(base, baseline, manifest, manual_evidence["git_commit"])
            elif merge_eligible and native_configs != workspace.normalize_config_directory(native_configs):
                base_manifest = workspace.copy_baseline(base, seed, standalone=True)
            else:
                # A native winner keeps its complete sealed inventory. For a
                # tuned promotion the verified run is the sole source of JSONs.
                config_source = base / native_configs if native_seed else workspace.exported_config_directory(base)
                base_manifest = _record_manifest(seed, prepare(
                    base, seed, tune_module=tune, fixed_module=native, frozen_configs=config_source,
                    verified_configs=None if native_seed else run["effective_configs"], environment=exports,
                ))
            control = None
            if merge_eligible:
                base_manifest, control, integration = _build_integrated_baseline(
                    incoming, previous, ranked, decisions, seed, baseline, round_id, staged.parent,
                )
                if any(plan.name == control.name or plan.proposal == control.proposal for plan in plans):
                    raise ValueError("An explicit candidate conflicts with the integration control")
            checks = {"baseline": {"device": device,
                                   "hits": check_config_hits(baseline, module=native, device=device, environment=exports)}}
            allowed = {file["path"] for file in base_manifest["required_files"] if file["role"] == "code"}
            results, skipped = {}, {}
            prior = list(_carried_candidates(incoming, previous, carried, plans, round_id, staged.parent)) if carried else []
            if {plan.proposal for plan in prior} & {plan.proposal for plan in plans}:
                raise ValueError("A replay suggestion alias conflicts with a new proposal ID")
            all_plans = [control, *plans] if control is not None else [*prior, *plans]
            modules = {"fixed_module": native, "tune_module": tune}
            for plan in all_plans:
                case = staged / "candidates" / plan.name
                scope = {tune.replace(".", "/") + ".py"} if plan.mode == "tune" else allowed
                try:
                    if plan.manual_origin is not None:
                        candidate = _apply_manual_replay(baseline, case, plan, comparison, modules)
                    else:
                        candidate = _apply_candidate(baseline, case, plan, comparison, scope)
                except ValueError as error:
                    if plan.prior_commit is None:
                        raise
                    skipped[plan.name] = str(error)
                    print(f"Skipping replay of {plan.name}: {error}", file=sys.stderr)
                    if case.is_dir():
                        case.rename(staged.parent / f"skipped-{plan.name}")
                    continue
                proposal_commit = candidate["git_commit"]
                if plan.mode == "tune":
                    if plan.manual_origin is None:
                        with workspace._stage_candidate(staged.parent) as scratch:
                            candidate = _tune_recipe(case, candidate, tune, exports, scratch)
                else:
                    try:
                        hits = check_config_hits(case, module=native, device=device, environment=exports)
                    except (OSError, ValueError) as error:
                        if plan is control:
                            raise ValueError(f"Integration control failed its native configuration check: {error}") from error
                        skipped[plan.name] = str(error)
                        print(f"Skipping candidate {plan.name}: {error}", file=sys.stderr)
                        case.rename(staged.parent / f"skipped-{plan.name}")
                        continue
                    checks[plan.name] = {"device": device, "hits": hits}
                if plan is control:
                    seed_tree = workspace._git(seed, "rev-parse", "HEAD^{tree}").stdout
                    control_tree = workspace._git(case, "rev-parse", "HEAD^{tree}").stdout
                    if seed_tree != control_tree or candidate["build_sha256"] != integration["seed_build_sha256"]:
                        raise ValueError("Integration control does not exactly restore the measured seed source")
                results[plan.name] = {"manifest": candidate, "commits": [proposal_commit], "mode": plan.mode}
            if not results:
                raise ValueError(f"No candidate could be packaged: {skipped}")
            descriptor = {
                "schema_version": 1, "phase": "round", "round_id": round_id,
                "candidates": list(results), "tune_module": tune, "fixed_module": native,
                "source_run_id": run["run_id"] if manual_evidence is None else None,
                "config_checks": checks, "skipped": skipped,
                "case_modes": {"baseline": "native", **{case: item["mode"] for case, item in results.items()}},
                "case_commits": {"baseline": base_manifest["git_commit"],
                                 **{case: item["manifest"]["git_commit"] for case, item in results.items()}},
                "proposal_commits": {case: item["commits"][0] for case, item in results.items()},
            }
            descriptor["carried_from"] = {plan.name: plan.prior_commit for plan in prior if plan.name in results}
            manual_replays = {plan.name: plan.prior_commit for plan in prior
                              if plan.manual_origin is not None and plan.name in results}
            if manual_replays:
                descriptor["manual_replays"] = manual_replays
            variants = {case: variant for case, variant in profile_variants.items() if case in results}
            if variants:
                descriptor["profile_variants"] = variants
            if integration is not None:
                descriptor["integration"] = integration
            if manual_evidence is not None:
                descriptor["manual_baseline"] = manual_evidence
            if integration is not None or profile_baseline:
                descriptor["profile_baseline"] = True
            if "profile_level" in settings:
                descriptor["profile_level"] = level
            descriptor["hardware_peaks"] = inherit_peaks(incoming, base, staged, run)
            if promotion is not None:
                descriptor["promotion"] = promotion
            _write_phase(staged, descriptor, checker)
        if promotion is not None or descriptor["carried_from"]:
            from optimization_log import record_promotion, record_replay_suggestions
            log = output_parent / OPTIMIZATION_LOG
            if promotion is not None:
                if {"manual", "manual_origin"} & promotion.keys():
                    detail = manual_summary["text"] if manual_summary is not None else None
                else:
                    detail = workspace._git(base, "show", "-s", "--format=%B", "--encoding=UTF-8",
                                            promotion["proposal_commit"]).stdout.decode().strip()
                record_promotion(log, manifest, promotion, detail)
            if descriptor["carried_from"]:
                record_replay_suggestions(log, output_parent / name)
    output = output_parent / name
    return {"phase": descriptor["phase"], "directory": str(output), "archive": str(output.with_name(name + ".zip")),
            "baseline": base_manifest, "candidates": results, "skipped": skipped, "promotion": promotion,
            "integration": integration}


def _verified_proposal(source, name, descriptor, base_head, parent_digest):
    manifest = workspace.load_verified(source)
    measured = workspace._head(source)
    proposal = descriptor["proposal_commits"].get(name)
    if (not measured or not isinstance(proposal, str) or not re.fullmatch(r"[a-f0-9]{40,64}", proposal)
            or manifest.get("parent_manifest_sha256") != parent_digest
            or manifest.get("parent_git_commit") != base_head or manifest.get("git_commit") != measured
            or descriptor["case_commits"].get(name) != measured):
        raise ValueError(f"Candidate {name} does not match the measured proposal from this baseline")
    workspace._git_baseline(source, manifest)
    manual = descriptor.get("manual_candidates", {}).get(name)
    replay = descriptor.get("manual_replays", {}).get(name)
    if manual is not None or replay is not None:
        mode = workspace._manual_mode(source, descriptor, manifest["entry"])
        if measured != proposal or mode != descriptor["case_modes"][name]:
            raise ValueError(f"Manual candidate {name} does not match the measured commit and mode")
        history = list(workspace._linear_commits(source, base_head, measured))
        if manual is not None:
            origin = manual["source_commit"]
            if (manifest.get("manual") != manual or origin not in {base_head, *(sha for _, sha in history)}
                    or manual["commits"] != workspace._manual_commits(source, origin, measured)):
                raise ValueError(f"Manual candidate {name} does not match its committed history")
        elif (manifest.get("manual_replay") != replay or manifest.get("manual_replay_mode") != mode
              or not isinstance(manifest.get("manual_origin"), dict) or history != [(base_head, measured)]):
            raise ValueError(f"Manual replay {name} does not match its committed patch")
        patch_digest = workspace._file_sha256(workspace._regular_file(source, workspace.PATCH))
        if patch_digest != manifest.get("changes_patch_sha256"):
            raise ValueError(f"Manual candidate {name} changes.patch differs from its sealed manifest")
        return manifest, proposal
    if workspace._git(source, "rev-list", "--parents", "-n", "1", proposal).stdout.decode().split() != [proposal, base_head]:
        raise ValueError(f"Candidate {name} does not match the measured proposal from this baseline")
    if descriptor["case_modes"][name] == "tune":
        parents = workspace._git(source, "rev-list", "--parents", "-n", "1", measured).stdout.decode().split()
        recipe = workspace._git_paths(source, "diff", "--no-renames", "--name-only", "-z", proposal, measured, "--")
        if parents != [measured, proposal] or "prof.py" not in recipe or recipe - {"prof.py", "prof.sh"}:
            raise ValueError(f"Candidate {name} changed outside its profiling recipe after the proposal")
    elif measured != proposal:
        raise ValueError(f"Candidate {name} changed after its measured proposal")
    return manifest, proposal


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "inspect":
        parser = argparse.ArgumentParser(prog="build_round.py inspect")
        parser.add_argument("source", type=Path, help="profiling return directory or ZIP")
        args = parser.parse_args(argv[1:])
        try:
            print(json.dumps(inspect_round(args.source)))
        except (OSError, ValueError, SyntaxError) as error:
            parser.exit(1, f"Cannot inspect optimization input: {error}\n")
        return 0
    if argv and argv[0] in {"next", "phase1", "phase2"}:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Use inspect SOURCE to find the baseline and next SOURCE SPEC OUTPUT to build a round.")
    parser.add_argument("source", type=Path, help="profiling return directory or ZIP")
    parser.add_argument("spec", type=Path, help="reviewed single-candidate patches")
    parser.add_argument("output_parent", type=Path, help="directory that receives the generated round and ZIP")
    parser.add_argument("--stamp", help="explicit build timestamp (YYYYMMDDHHMMSS)")
    parser.add_argument("--merge-eligible", action="store_true", help="build an integrated native baseline and measured-seed control")
    args = parser.parse_args(argv)
    try:
        result = build_next_round(args.source, args.spec, args.output_parent, stamp=args.stamp,
                                  merge_eligible=args.merge_eligible)
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(1, f"Cannot build next round: {error}\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
