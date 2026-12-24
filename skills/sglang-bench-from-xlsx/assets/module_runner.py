"""One sheet, one launcher. The host side deliberately never imports torch."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from module_native import BACKEND_MODULES
from module_schedule import build_groups, summary


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("positional_backend", nargs="?", choices=BACKEND_MODULES,
                   help="default: select the native backend for each module")
    p.add_argument("--attention-backend", choices=BACKEND_MODULES)
    p.add_argument("--module")
    p.add_argument("--phase", choices=["prefill", "decode", "target_verify", "draft_decode",
                                        "draft_extend", "dspark"])
    p.add_argument("--row", type=int, help="select an Excel row, including a non-default KV depth")
    p.add_argument("--seed", type=int)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=5, help="timed forwards per workload (default: 5)")
    p.add_argument("--rounds", type=int, default=1, help="decode rounds starting at the Excel context")
    p.add_argument("--one-chunk", action="store_true",
                   help="legacy prefill mode: first chunk of each source row, including all slices")
    p.add_argument("--page-size", type=int, default=os.environ.get("PAGE_SIZE"))
    p.add_argument("--no-dump", action="store_true")
    p.add_argument("--profile", action=argparse.BooleanOptionalAction, default=True,
                   help="collect an independent device trace (default: enabled)")
    p.add_argument("--profile-stage", choices=["all", "prefill", "decode"], default="all")
    p.add_argument("--profile-record-shapes", action="store_true")
    p.add_argument("--profile-start-step", type=int, default=0)
    p.add_argument("--profile-steps", type=int, default=1)
    p.add_argument("--profile-prefix", "--profile-filename-prefix", default="profile")
    p.add_argument("--tag", default="", help="optional label for comparing builds or backends")
    p.add_argument("--result-dir", type=Path, help="override the run parent and shared CSV root")
    task = p.add_mutually_exclusive_group()
    task.add_argument("--dry-run", action="store_true", help="inspect groups and dimensions, offline")
    task.add_argument("--check", action="store_true", help="probe imports, symbols and device memory")
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.attention_backend and args.positional_backend and args.positional_backend != args.attention_backend:
        p.error("conflicting attention backends")
    args.requested_backend = args.attention_backend or args.positional_backend
    if min(args.warmup, args.profile_start_step) < 0 or min(args.rounds, args.repeat, args.profile_steps) < 1:
        p.error("invalid timing or profile window")
    if args.page_size is not None and args.page_size <= 0:
        p.error("--page-size must be positive")
    if args.row is not None and args.row <= 0:
        p.error("--row must be positive")
    root = args.config.resolve().parent
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("schema") != 2:
        p.error("expected a native module plan, regenerate this worksheet with --sglang-root")
    if args.one_chunk and cfg["stage"] != "prefill":
        p.error("--one-chunk applies to prefill")
    if args.profile and args.profile_stage not in ("all", cfg["stage"]):
        p.error("profile stage does not match this worksheet")
    if cfg["stage"] == "prefill" and (args.profile_start_step or args.profile_steps != 1):
        p.error("profile step options apply to decode. Use --row for prefill")
    if cfg["stage"] == "decode" and args.rounds > cfg["output_len"]:
        p.error("--rounds exceeds the output length")
    if (args.profile and cfg["stage"] == "decode"
            and args.profile_start_step + args.profile_steps > cfg["output_len"]):
        p.error("profiler window exceeds the output length")
    if args.seed is None:
        args.seed = cfg["seed"]
    args.dump = not args.no_dump and os.environ.get("DUMP_INPUTS", "1") != "0"
    args.dump_root = Path(os.environ.get("TRITON_DUMP_DIR", root / "tritonx_dump")).resolve()
    args.trace_dir = Path(os.environ.get("SGLANG_TORCH_PROFILER_DIR", root / "profiles")).resolve()
    try:
        groups = build_groups(cfg, args)
    except ValueError as exc:
        p.error(str(exc))
    backends = {g[0]["backend"] for g in groups}
    args.backend = next(iter(backends)) if len(backends) == 1 else "mixed"
    return args, cfg, groups


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def reserve_run(root, trace_root, prefix):
    """Atomically reserve the same local timestamp in both output trees."""
    root.mkdir(parents=True, exist_ok=True)
    if trace_root is not None:
        trace_root.mkdir(parents=True, exist_ok=True)
    while True:
        now = datetime.now().astimezone()
        folder = root / f"{prefix}-{now:%Y%m%d%H%M%S}"
        try:
            folder.mkdir()
            if trace_root is not None and trace_root != root:
                try:
                    (trace_root / folder.name).mkdir()
                except OSError:
                    # Only the empty directory just reserved here belongs to us.
                    folder.rmdir()
                    raise
        except FileExistsError:
            time.sleep(1 - now.microsecond / 1_000_000)
            continue
        return folder, now.isoformat()


def main(argv):
    args, cfg, groups = parse(argv)
    if args.worker:
        from module_worker import execute
        index, offset, folder = args.worker
        cases = groups[int(index)][int(offset):]
        args.backend = cases[0]["backend"]
        args.trace_dir /= Path(folder).name
        execute(cases, args, Path(folder))
        return 0
    plan = dict(workbook=cfg["workbook"], sheet=cfg["sheet"], backend=args.backend,
                requested_backend=args.requested_backend,
                model=cfg["model"], original_backends=cfg["original_backends"],
                notes=cfg["notes"], logical_layers="one native layer per source module",
                initialization_count=sum(not g[0].get("unsupported_reason") for g in groups),
                one_chunk=args.one_chunk, profile=args.profile, dump=args.dump,
                repeat=args.repeat, warmup=args.warmup, tag=args.tag,
                seed=args.seed, stage=cfg["stage"], rounds=args.rounds,
                groups=[summary(g, i) for i, g in enumerate(groups)])
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    if args.dump and cfg["dump_targets"] and not cfg["capture_attention"]:
        for backend in sorted({c["backend"] for g in groups for c in g
                               if not c.get("unsupported_reason") and not c["targets_to_capture"]}):
            print(f"No sampling targets configured for {backend}. Skipping input capture.")
    book = args.config.resolve().parent
    root = (args.result_dir or book / "results").resolve()
    public_root = root if args.result_dir or not cfg.get("directory_package") else book.parent / "results"
    profile = args.profile and not args.check and plan["initialization_count"] > 0
    folder, timestamp = reserve_run(root, args.trace_dir if profile else None,
                                    f"{args.config.stem}-{args.backend}")
    plan.update(run_id=folder.name, timestamp=timestamp,
                public_root=str(public_root))
    print(f"Results: {folder}", flush=True)
    status = folder / "cases.jsonl"
    failures = []
    results = []
    reports_complete = True
    for i, group in enumerate(groups):
        first = group[0]
        print(f"Group {i} {first['module']} backend={first['backend']} "
              f"({first['backend_reason']}) rows={','.join(str(c['row']) for c in group)}",
              flush=True)
        first_result = len(results)
        offset = 0
        while offset < len(group):
            c = group[offset]
            count = len(read_rows(status))
            reason = c.get("unsupported_reason")
            if not reason:
                cmd = [sys.executable, "-B", str(Path(__file__).resolve()), *argv,
                       "--worker", str(i), str(offset), str(folder)]
                proc = subprocess.run(cmd, check=False)
                fresh = read_rows(status)[count:]
                if fresh:
                    offset += len(fresh)
                    if proc.returncode and offset == len(group):
                        failures.append(f"{c['id']} worker exit {proc.returncode}")
                    continue
                reason = f"worker exit {proc.returncode} before recording a forward"
                # A loader failure is common to this whole group.
            with status.open("a", encoding="utf-8") as out:
                for rem in group[offset:]:
                    state = "UNSUPPORTED" if rem.get("unsupported_reason") else "FAILED"
                    print(f"{state} {rem['module']} row={rem['row']} backend={rem['backend']}: {reason}")
                    out.write(json.dumps(dict(id=rem["id"], module=rem["module"], phase=rem["phase"],
                                              runtime_group=i, public_group=rem["public_group"],
                                              source_group=rem["group"],
                                              row=rem["row"], rank=rem["rank"], reason=reason,
                                              backend=rem["backend"], native=rem["native"], status=state,
                                              requested_backend=args.requested_backend,
                                              backend_reason=rem["backend_reason"], derived=rem["derived"],
                                              source=rem["source"], target_rows=rem["targets"],
                                              forward="NOT_RUN", capture="OFF", profile="OFF"),
                                         ensure_ascii=False) + "\n")
            break
        group_results = read_rows(status)[first_result:]
        results.extend(group_results)
        if not args.check:
            try:
                from module_results import write_group
                if [r["id"] for r in group_results] != [c["id"] for c in group]:
                    raise ValueError("worker returned inconsistent case IDs")
                plan["groups"][i]["reports"] = write_group(folder, plan, i, group, group_results)
            except Exception as exc:
                # Do not lose later groups, or publish partial CSVs as a complete run.
                reports_complete = False
                failures.append(f"Group {i} CSV export failed: {exc}")
                print(failures[-1], file=sys.stderr, flush=True)
    counts = {status: sum(r["status"] == status for r in results)
              for status in ("EXECUTED", "CHECKED", "UNSUPPORTED", "SKIPPED_OOM", "FAILED")}
    plan["counts"] = counts
    print(" ".join(f"{key}={value}" for key, value in counts.items()))
    plan.update(cases=results, failures=failures, check_only=args.check,
                traces=str(args.trace_dir / folder.name), dump_root=str(args.dump_root))
    if profile:
        try:
            from module_results import write_triton_summary
            plan["triton_summary"] = write_triton_summary(Path(plan["traces"]), results)
            if plan["triton_summary"]:
                print(f"Triton CSV: {plan['triton_summary']}")
        except Exception as exc:
            failures.append(f"Triton summary failed: {exc}")
            print(failures[-1], file=sys.stderr, flush=True)
    if not args.check and reports_complete:
        try:
            from module_results import publish
            plan["reports"] = publish(folder, plan, results, public_root)
            for level, paths in plan["reports"].items():
                print(f"{level} CSV: " + ", ".join(str(p) for p in paths.values() if p))
        except Exception as exc:
            failures.append(f"CSV summary failed: {exc}")
            print(failures[-1], file=sys.stderr, flush=True)
    (folder / "result.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Summary: {folder / 'result.json'}")
    return int(bool(failures) or counts["FAILED"] > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
