"""Build a KernelFDE optimization round from a sealed baseline and reviewed patches."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sys


SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parents[1] / "standalone-triton-op" / "scripts"))
import profile_workspace as workspace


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


def _text(record: dict, key: str) -> str:
    value = record.get(key)
    workspace._require_string(value, key)
    return value


def _read_spec(path: Path) -> tuple[str, list[Candidate], str | None]:
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict):
        raise ValueError("The round spec must be a JSON object")
    comparison = _text(spec, "comparison_run_id")
    candidates = spec.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("The round spec must list at least one candidate")
    plans = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be a JSON object")
        name = _text(candidate, "name")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in {"baseline", "full_opts"}:
            raise ValueError(f"Invalid or reserved candidate name: {name}")
        workspace._parts(name)
        proposal = _text(candidate, "proposal_id")
        detail = _text(candidate, "text")
        patch_path = _text(candidate, "patch")
        patch = (path.parent / patch_path).resolve()
        if not patch.is_file():
            raise ValueError(f"Patch does not exist: {patch}")
        plans.append(Candidate(name, proposal, detail, patch))
    if len({plan.name for plan in plans}) != len(plans):
        raise ValueError("Candidate names must be unique")
    proposals = [plan.proposal for plan in plans]
    combined = spec.get("combined_proposal_id")
    if len(plans) > 1:
        combined = _text(spec, "combined_proposal_id")
        proposals.append(combined)
    elif combined is not None:
        raise ValueError("A combined proposal requires multiple candidates")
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
    output_parent.mkdir(parents=True, exist_ok=True)
    output = output_parent / _round_name(original["pt_path"], stamp)
    archive = output.with_name(output.name + ".zip")
    lock = output.with_name(f".{output.name}.round.lock")
    with workspace._exclusive(lock):
        for target in (output, archive):
            if workspace._exists(target):
                raise FileExistsError(target)
        with workspace._stage_candidate(output_parent) as scratch:
            root = scratch / output.name
            baseline = root / "baseline"
            candidates = root / "candidates"
            base_manifest = workspace.copy_baseline(base, baseline, standalone=True)
            allowed = set(workspace._source_paths(base_manifest))
            results = {}
            for plan in plans:
                candidate = candidates / plan.name
                workspace.clone(baseline, candidate, proposal=plan.proposal, comparison_run=comparison,
                                shared_input=True)
                workspace._git(candidate, "apply", "--cached", "--", str(plan.patch))
                changed = workspace._git_paths(candidate, "diff", "--cached", "--no-renames", "--name-only", "-z", "--")
                if changed - allowed:
                    raise ValueError(f"Patch for {plan.name} changes files outside the profiling manifest")
                workspace._git(candidate, "apply", "--", str(plan.patch))
                message = plan.detail if plan.detail.startswith("优化详情：") else f"优化详情：{plan.detail}"
                manifest = workspace.package(baseline, candidate, message=message)
                results[plan.name] = {"manifest": manifest, "commits": [manifest["git_commit"]]}
            if combined is not None:
                manifest, commits = _build_combined(baseline, candidates, plans, combined, comparison, scratch)
                results["full_opts"] = {"manifest": manifest, "commits": commits}
            shutil.copyfile(SCRIPTS / "run_round.py", root / "run_round.py")
            shutil.copyfile(SCRIPTS / "hbm_bandwidth.py", root / "hbm_bandwidth.py")
            if base_manifest["operator"] == "decode_attention_fwd" and "fixed-profile-matrix" in results:
                shutil.copyfile(SCRIPTS / "check_decode_attention.py", root / "check_decode_attention.py")
            _write_readme(root, base_manifest["operator"], results)
            staged_archive = workspace.archive_round(root)
            if workspace._exists(output) or workspace._exists(archive):
                raise FileExistsError(f"The round destination was claimed during generation: {output}")
            root.rename(output)
            try:
                workspace._publish_file(staged_archive, archive)
            except OSError:
                output.rename(root)
                raise
    return {"directory": str(output), "archive": str(archive), "baseline": base_manifest, "candidates": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="sealed baseline profiling workspace")
    parser.add_argument("spec", type=Path, help="JSON specification with candidate patches and proposal IDs")
    parser.add_argument("output_parent", type=Path, help="directory that receives the generated round and ZIP")
    parser.add_argument("--stamp", help="reuse an explicit time stamp (YYYYMMDDHHMMSS) in output names")
    args = parser.parse_args()
    try:
        result = build_round(args.baseline, args.spec, args.output_parent, stamp=args.stamp)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot build optimization round: {error}\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
