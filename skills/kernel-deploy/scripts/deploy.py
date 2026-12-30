"""Prepare a standalone release, seal device comparisons and publish the verified candidate."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import decode_cases
import run_deploy
from release_files import make_patch, publish, read_files
from release_package import (
    config_files, config_groups, dependencies, digest, identify, inventory, main_files,
    merge_configs, normalize_package, snapshot_configs, validate_package, workspace,
)


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[2] / "output"
ADAPTERS = {"decode_attention_fwd": decode_cases.prepare_cases}
RUNNERS = ("run_deploy.py", "correctness_check.py")
PATCH = "changes.patch"
LOG = "部署记录.md"
EVENTS = "部署记录.events.json"


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def load(run, name):
    return json.loads(read_files(run, [name])[name])


def verified(root, hashes):
    files = read_files(root, hashes)
    if inventory(files) != hashes:
        raise ValueError(f"File missing or changed since preparation: {root}")
    return files


def _record(run, info, status, detail):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    info.update(status=status, updated=now)
    parent = run.parent
    manifest = f"{run.name}/manifest.json"
    current = read_files(parent, [LOG, EVENTS, manifest])
    events = json.loads(current.get(EVENTS, b"[]"))
    events.append(dict(id=run.name, status=status, time=now, dest=info["dest"],
                       manifest=manifest, detail=detail, winner=info.get("winner")))
    text = current.get(LOG, f"# {info['operator']} 部署记录\n".encode()).decode("utf-8")
    text += (f"\n## {run.name} · {status}\n\n{now} · {detail}\n\n"
             f"目标目录 `{info['dest']}` · [部署清单]({manifest})\n")
    if status == "prepared":
        text += (f"\n来源 `{info['source']}`，提交 `{info.get('commit') or '未提供'}`。"
                 f"[用例与来源]({run.name}/cases.json)\n")
        for line in info["notes"] + info["review"]:
            text += f"\n- {line}\n"
    if status in ("published", "unchanged"):
        text += (f"\n[优化源码到发布文件的差异]({run.name}/candidates/{info['winner']}/{PATCH})"
                 f" · [静态检查]({run.name}/verification/static.json)\n")
    if "decision" in info and status in ("published", "rejected", "unchanged"):
        text += f"\n[设备验收]({run.name}/verification/decision.json)\n"
        for candidate, result in info["decision"]["candidates"].items():
            for row in result["cases"]:
                text += (f"\n- {candidate} · {row['reference']} · `{row['case']}` "
                         f"{row['reference_us']:.3f} → {row['candidate_us']:.3f} µs "
                         f"（{row['change_percent']:+.2f}%）\n")
            for reason in result["reasons"]:
                text += f"\n- {candidate} · {reason}\n"
    publish(parent, current, {LOG: text.encode(), EVENTS: encode(events), manifest: encode(info)})


def _run(run, allowed):
    info = load(run, "manifest.json")
    if info["id"] != run.name or info["status"] not in allowed:
        raise ValueError(f"Invalid deployment or state {info['status']!r}, expected {allowed}")
    return info


def _forbidden(report):
    values = []
    for item in report["sources"]:
        values.append(item["sha256"])
        suffix = Path(item["path"]).stem.rsplit("-", 1)[-1]
        if re.fullmatch(r"[0-9a-fA-F]{10,64}", suffix):
            values.append(suffix)
    return values


def _list_cases(root, stem, cases):
    outputs = []
    for name in main_files(stem)[1:]:
        result = subprocess.run([sys.executable, "-I", "-B", "-S", "-X", "utf8", name, "--list-cases"],
                                cwd=root, timeout=60, capture_output=True)
        if result.returncode:
            raise ValueError(f"{name} --list-cases failed: {result.stderr.decode(errors='replace')}")
        outputs.append(result.stdout.decode("utf-8").splitlines())
    listed = {line.split()[0] for line in outputs[0] if line and not line[0].isspace()}
    if not listed or outputs[0] != outputs[1] or not cases <= listed:
        raise ValueError(f"Case listing differs or is incomplete in {root}")
    return outputs[0]


def _inputs(run, info):
    raw = verified(run, {"cases.json": info["cases_sha256"]})
    return json.loads(raw["cases.json"])


def prepare(source, *, library=None, dest=None, records=None):
    source = Path(source).absolute()
    profile, stem = identify(source)
    op, entry = profile["operator"], profile["entry"]
    if entry not in ADAPTERS:
        raise ValueError(f"Add a case adapter for {entry} before deploying")
    if dest is not None and library is not None:
        raise ValueError("Choose either --library or --dest")
    dest = (Path(dest) if dest is not None else Path(library or OUTPUT / "release") / op).absolute()
    records = (Path(records or OUTPUT / "deployment") / op).absolute()
    paths = [p.resolve() for p in (source, dest, records)]
    if any(p.is_relative_to(q) for i, p in enumerate(paths) for j, q in enumerate(paths) if i != j):
        raise ValueError("Source, destination and deployment records must be separate directories")
    folder = workspace.fixed_config_directory(profile)
    raw, before, merged = dependencies(stem, source, dest)
    kernel, bench, tune = main_files(stem)
    incoming = config_files(source, folder)
    existing = config_files(dest)
    if not incoming:
        raise ValueError(f"No configuration exports in {source / (folder or workspace.CONFIG_DIRECTORY)}")
    before.update(existing)
    # Snapshot the previous delivery's patch for rollback, never as a diff input.
    before.update(read_files(dest, [PATCH]))
    # Only copy the approved module closure. PT and profiling scripts never enter the staging trees.
    build = ADAPTERS[entry]
    clean_bench, clean_tune, initial = build(source, None, stem, entry)
    clean = normalize_package({**raw, bench: clean_bench, tune: clean_tune})
    raw.update(incoming)  # Keep the original paths and loader as the patch base.
    clean.update(merge_configs({}, incoming, {})[0])
    if bench in before or tune in before:
        merged[bench], merged[tune], report = build(source, dest, stem, entry)
    else:
        merged[bench], merged[tune], report = clean_bench, clean_tune, initial
    merged = normalize_package(merged)
    configs, changes = merge_configs(existing, incoming, report["old"])
    merged.update(configs)
    reference = before.get(kernel)
    validate_package(clean, stem, entry, forbidden=_forbidden(report))
    validate_package(merged, stem, entry, reference, _forbidden(report))
    merged[PATCH] = make_patch(raw, merged)

    review = []
    if reference is not None and merged[kernel] != clean[kernel]:
        review.append("推理实现不同。以目标实现为基础合并 kernel 和 host，检查调优入口、配置键及分派。")
    if reference and tune in before and merged[tune] != clean[tune]:
        review.append("调优脚本存在差异。保留已有功能并核对调优绑定。")
    materialized = any(Path(name).name == "config.json" for name, _ in config_groups(existing).values())
    if any(c["affects_old"] for c in changes) or (reference and (materialized or not report["old"] and changes)):
        review.append("配置冲突或新增键可能影响旧用例。按完整配置复测。")

    notes = []
    if b"_TRUST_LINEAR_PAGES = True" in merged[kernel]:
        notes.append("融合路径要求 KV 页首对齐且有效槽连续，调用方只依赖 o，不依赖 attn_logits 或 attn_lse 写回。")
        if b"TRUST_LINEAR_PAGES=" not in merged[tune]:
            notes.append("推理显式信任连续页，调优入口使用默认关闭值。性能以最终推理入口为准。")
    if report["renames"]:
        notes.append("已转换旧式用例名，名称映射见 cases.json。")

    run = records / (f"deploy-{op}-{datetime.now():%Y%m%d%H%M%S}-{uuid4().hex[:6]}")
    cases_raw = encode(report)
    info = dict(schema_version=1, id=run.name, operator=op, entry=entry, stem=stem,
                source=str(source), dest=str(dest), commit=profile.get("git_commit"),
                build=profile.get("build_sha256"), cases_sha256=digest(cases_raw),
                origin=inventory(raw), baseline=inventory(before), source_files=inventory(clean),
                staged=inventory(merged), config_changes=changes, review=review, notes=notes,
                device_verified=False)
    publish(run, {}, {"cases.json": cases_raw})
    publish(run / "source", {}, clean)
    publish(run / "baseline", {}, before)
    publish(run / "candidates/merged", {}, merged)
    listed = _list_cases(run / "candidates/merged", stem, report["old"].keys() | report["new"].keys())
    publish(run, {}, {"verification/static.json": encode(dict(
        listed=listed, inference_unchanged=merged[kernel] == raw[kernel],
        modules=sorted(merged.keys() - {PATCH}), patch=PATCH,
        config_count=len(configs), input_count=len(report["sources"]),
        provenance_checked=True, device_verified=False))})
    _record(run, info, "prepared", f"已有 {len(report['old'])} 个用例，本次输入覆盖 {len(report['new'])} 个用例，"
            f"涉及 {len(changes)} 项配置变化。")
    return run


def _staged(run, info, report, candidate, *, patch_source=None):
    root = run / "candidates" / candidate
    required = info["staged"].keys() - {PATCH}
    files = read_files(root, required)
    files.update(config_files(root))
    if not required <= files.keys():
        raise ValueError("Missing files in staged candidate")
    kernel, bench, tune = main_files(info["stem"])
    for name in required:
        if name not in (kernel, bench, tune) and name.endswith(".py") and digest(files[name]) != info["staged"][name]:
            raise ValueError(f"Do not overwrite shared dependency {name}")
    baseline = verified(run / "baseline", info["baseline"])
    groups = validate_package(files, info["stem"], info["entry"], baseline.get(kernel), _forbidden(report))
    for identity, (_, entries) in config_groups(snapshot_configs(baseline)).items():
        if identity not in groups or entries.keys() - groups[identity][1].keys():
            raise ValueError(f"Candidate dropped existing configuration keys for {identity}")
    _list_cases(root, info["stem"], report["old"].keys() | report["new"].keys())
    # Manual merges can change any candidate before pack. Regenerate once when
    # sealing, then publish the exact patch bound to the selected candidate.
    previous = read_files(root, [PATCH])
    if patch_source is not None:
        files[PATCH] = make_patch(patch_source, files)
        publish(root, previous, {PATCH: files[PATCH]})
    else:
        if PATCH not in previous:
            raise ValueError(f"Missing {candidate}/{PATCH}. Prepare or pack again.")
        files.update(previous)
    return files


def _check_destination(info, expected):
    dest = Path(info["dest"])
    names = info["baseline"].keys() | info["staged"].keys() | expected.keys()
    if read_files(dest, names) != expected or config_files(dest) != snapshot_configs(expected):
        raise ValueError("Destination has changed. Prepare a fresh deployment.")


def _origin(info):
    source = Path(info["source"])
    files = verified(source, info["origin"])
    folder = workspace.config_directory(files)
    if config_files(source, folder) != snapshot_configs(files):
        raise ValueError("Source configurations changed. Prepare a fresh deployment.")
    return files


def pack(run, note=None):
    info = _run(run, {"prepared", "rejected", "pending"})
    report = _inputs(run, info)
    before = verified(run / "baseline", info["baseline"])
    _check_destination(info, before)
    if not report["old"] and main_files(info["stem"])[0] in before:
        raise ValueError("Restore old benchmark cases before comparing a change to an existing kernel")
    origin = _origin(info)
    # The rollback snapshot stays byte-exact. Only the copy shipped for replay
    # uses the new directory, with the loader and the same native exports.
    controls = {"baseline": normalize_package({k: v for k, v in before.items() if k != PATCH}),
                "source": verified(run / "source", info["source_files"])}
    candidates = ["merged"]
    routes = load(run, "routes.json") if (run / "routes.json").exists() else {}
    if (run / "candidates/dispatched").is_dir():
        candidates.append("dispatched")
    files = read_files(HERE, RUNNERS)
    for name in candidates:
        candidate = _staged(run, info, report, name, patch_source=origin)
        controls[f"candidates/{name}"] = candidate
        if name == "dispatched" or name in routes:
            required = report["old"].keys() | report["new"].keys()
            if set(routes.get(name, {})) != required or not all(
                    isinstance(seq, list) and seq and all(isinstance(k, str) for k in seq)
                    for seq in routes[name].values()):
                raise ValueError(f"Specify the expected kernels for every {name} case in routes.json")
    kernel = main_files(info["stem"])[0]
    if kernel in before and controls["baseline"][kernel] != controls["source"][kernel] and not note:
        raise ValueError("Review and merge the inference changes, then describe the integration with --note")
    for prefix, tree in controls.items():
        files.update({f"{prefix}/{name}": data for name, data in tree.items()})
    plan = {key: info[key] for key in ("id", "operator", "entry", "stem")}
    plan.update(schema_version=1, old=report["old"], new=report["new"], candidates=candidates,
                files=inventory(files), routes=routes, note=note, configs=run_deploy.configs(None, files))
    files["deploy.json"] = encode(plan)
    info["deploy_sha256"] = digest(files["deploy.json"])
    plan_path = run / "deploy.json"
    plan_path.write_bytes(files["deploy.json"])
    path = run.parent / (run.name + ".zip")
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    _record(run, info, "pending", f"等待 HCU 回传。{note or ''}")
    return path


def _select(run, info, result):
    plan = json.loads(verified(run, {"deploy.json": info["deploy_sha256"]})["deploy.json"])
    with ZipFile(result) as bundle:
        if bundle.namelist() != ["results.json"]:
            raise ValueError("Expected a single results.json in the return archive")
        raw = bundle.read("results.json")
    measurements = json.loads(raw)
    decision = run_deploy.decide(plan, measurements)
    info["decision"] = decision
    verification = run / "verification"
    (verification / "results.json").write_bytes(raw)
    (verification / "decision.json").write_bytes(encode(decision))
    if not decision["winner"]:
        _record(run, info, "rejected", "回传未通过逐例验收，目标目录未修改。")
        raise ValueError(f"No eligible candidate. See {verification / 'decision.json'}")
    info["device_verified"] = True
    prefix = "candidates/" + decision["winner"] + "/"
    return decision["winner"], {k[len(prefix):]: v for k, v in plan["files"].items() if k.startswith(prefix)}


def release(run, result=None):
    info = _run(run, {"prepared", "pending", "rejected"})
    report = _inputs(run, info)
    before = verified(run / "baseline", info["baseline"])
    _check_destination(info, before)
    if info["status"] == "prepared":
        if info["review"] or result is not None:
            raise ValueError("This deployment requires pack and device verification")
        name, hashes = "merged", info["staged"]
    else:
        if result is None:
            raise ValueError("Device return archive required")
        name, hashes = _select(run, info, result)
    files = _staged(run, info, report, name)
    if inventory(files) != hashes:
        raise ValueError("Candidate differs from verified files. Repack before publishing.")
    _origin(info)
    info.update(winner=name, published=hashes, patch_sha256=hashes[PATCH],
                changed=sorted(k for k in files.keys() | before.keys() if files.get(k) != before.get(k)))
    dest = Path(info["dest"])
    _check_destination(info, before)
    publish(dest, before, files)
    try:
        check = "设备逐例复测通过" if info["device_verified"] else "静态检查通过，未进行设备复测"
        _record(run, info, "published" if info["changed"] else "unchanged",
                f"{name}，{check}。变更 {len(info['changed'])} 个文件。")
    except Exception:
        publish(dest, files, before)
        raise
    return dest


def rollback(run):
    info = _run(run, {"published"})
    dest = Path(info["dest"])
    files = verified(dest, info["published"])
    before = verified(run / "baseline", info["baseline"])
    _check_destination(info, files)
    publish(dest, files, before)
    try:
        _record(run, info, "rolled_back", "已按部署前快照恢复受管文件及原有补丁。")
    except Exception:
        publish(dest, before, files)
        raise
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    new = commands.add_parser("prepare", help="stage a deployment without changing the destination")
    new.add_argument("source", type=Path)
    group = new.add_mutually_exclusive_group()
    group.add_argument("--library", type=Path, help="library root, appends operator name")
    group.add_argument("--dest", type=Path, help="exact operator directory")
    new.add_argument("--records", type=Path, help="override the deployment record root")
    for cmd in ("pack", "publish", "rollback"):
        sub = commands.add_parser(cmd)
        sub.add_argument("run", type=Path, help="deployment directory returned by prepare")
        if cmd == "pack":
            sub.add_argument("--note", help="explain how the candidate integrates the optimized code")
        if cmd == "publish":
            sub.add_argument("--results", type=Path, help="device return ZIP")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            run = prepare(args.source, library=args.library, dest=args.dest, records=args.records)
            info = load(run, "manifest.json")
            print(json.dumps({"run": str(run), "dest": info["dest"], "review": info["review"],
                              "next": "pack" if info["review"] else "publish"}, ensure_ascii=False))
        elif args.action == "pack":
            print(pack(args.run, args.note))
        elif args.action == "publish":
            print(release(args.run, args.results))
        else:
            print(rollback(args.run))
    except (ValueError, SyntaxError, KeyError, OSError, BadZipFile, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
