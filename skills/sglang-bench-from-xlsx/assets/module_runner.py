"""One sheet, one launcher. The host side deliberately never imports torch."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from module_native import BACKEND_MODULES, SPECIAL
from module_schedule import build_groups, summary


DSA_FIELDS = ("dsa_prefill_backend", "dsa_decode_backend")


def _parser(config, cfg):
    defaults = sorted({SPECIAL.get(c["family"], "triton") for c in cfg["cases"]})
    supported = defaults + (["fa3"] if "triton" in defaults else [])
    backends = "{" + ",".join(supported) + "}"
    prog = config.with_suffix(".sh").name
    examples = [f"  bash {prog} --dry-run", f"  bash {prog} --repeat 10 --no-dump"]
    if "triton" in defaults:
        examples.append(f"  bash {prog} fa3")
    if "dsv4" in defaults:
        examples.extend([f"  SGLANG_HACK_FLASHMLA_BACKEND=triton bash {prog}",
                         "DSV4 uses native defaults unless overridden via the HCU environment."])
    choices = cfg.get("dsa_choices", {})
    if cfg.get("family") == "hy4":
        examples.append("HYV4 uses FlashMLA DSA. The reference DAS build supports FP8 sinks on HCU only.")
    elif choices:
        examples.append("DSA choices from " + cfg.get("dsa_choice_source", "the generated worksheet"))
        if all("triton" in choices[k] for k in DSA_FIELDS):
            examples.extend([f"  bash {prog} dsa triton,triton",
                             f"  bash {prog} --dsa-prefill-backend triton --dsa-decode-backend triton",
                             "DSA triton requires ROCm/HIP."])
        else:
            examples.extend([f"  bash {prog} dsa",
                             "The selected SGLang source does not support Triton for both DSA stages."])
        if "triton_sparse_mla" in choices[DSA_FIELDS[0]]:
            examples.append("triton_sparse_mla requires CUDA SM90+ and <=32 Q heads per rank, "
                            "even when initializing decode. It cannot be paired with HIP triton.")
        examples.append("Omitted DSA fields are left to SGLang (device and KV dtype dependent).")
    p = argparse.ArgumentParser(
        prog=prog, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"{cfg['model']} | {cfg['sheet']} | {cfg['stage']} | default: {', '.join(defaults)}",
        epilog="Examples and device notes\n" + "\n".join(examples))

    def positional_backend(value):
        if choices and "," in value:
            raise argparse.ArgumentTypeError(
                f"expected dsa PREFILL,DECODE. See 'bash {prog} -h' for supported pairs.")
        return value

    p.add_argument("positional_backend", nargs="?", type=positional_backend,
                   choices=BACKEND_MODULES, metavar=backends,
                   help="omit to select each module's native backend")
    p.add_argument("--attention-backend", choices=BACKEND_MODULES, metavar=backends,
                   action="append", help="equivalent to the first positional argument")
    if choices:
        p.add_argument("dsa_pair", nargs="?", metavar="PREFILL,DECODE",
                       help="optional second argument after dsa, in this order on both stages")
        for key in DSA_FIELDS:
            p.add_argument("--" + key.replace("_", "-"), action="append",
                           metavar="NAME", help="Choices: " + ", ".join(choices[key]))
    p.add_argument("--module")
    phases = sorted({c["phase"] for c in cfg["cases"]})
    p.add_argument("--phase", choices=phases)
    p.add_argument("--row", type=int, help="select an Excel row, including a non-default KV depth")
    p.add_argument("--seed", type=int)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=5, help="timed forwards per workload (default: 5)")
    decode = cfg["stage"] == "decode"
    sizes = cfg.get("format") == "sizes"
    if sizes:
        p.add_argument("--all-cases", action="store_true",
                       help="run all matching sizes instead of the smallest, upper median and largest")
        p.add_argument("--input-len", type=int, choices=sorted({c["input_len"] for c in cfg["cases"]}),
                       help="prompt length in tokens (1K = 1024)")
        if decode:
            p.add_argument("--bs", type=int, help="select an actual per-device batch size")
        else:
            p.add_argument("--q-tokens", type=int, help="select the total per-device query rows")
    p.add_argument("--rounds", type=int, default=1,
                   help="decode rounds starting at the Excel context" if decode else argparse.SUPPRESS)
    p.add_argument("--one-chunk", action="store_true",
                   help=argparse.SUPPRESS if decode or sizes else "first chunk of every source row, including all slices")
    p.add_argument("--page-size", type=int, default=os.environ.get("PAGE_SIZE"))
    p.add_argument("--no-dump", action="store_true")
    # Login nodes may use a pre-3.9 argparse for help and offline planning.
    # Both actions write the same destination so the last flag wins.
    p.add_argument("--profile", action="store_true", default=True,
                   help="collect an independent device trace (default: enabled)")
    p.add_argument("--no-profile", dest="profile", action="store_false",
                   help="skip the independent device trace")
    p.add_argument("--profile-stage", choices=["all", cfg["stage"]], default="all")
    p.add_argument("--profile-record-shapes", action="store_true")
    p.add_argument("--profile-start-step", type=int, default=0,
                   help="first step (default: 0)" if decode else argparse.SUPPRESS)
    p.add_argument("--profile-steps", type=int, default=1,
                   help="number of steps (default: 1)" if decode else argparse.SUPPRESS)
    p.add_argument("--profile-prefix", "--profile-filename-prefix", default="profile")
    p.add_argument("--tag", default="", help="optional label for comparing builds or backends")
    p.add_argument("--result-dir", type=Path, help="override the run parent and shared CSV root")
    task = p.add_mutually_exclusive_group()
    task.add_argument("--dry-run", action="store_true", help="inspect groups and dimensions, offline")
    task.add_argument("--check", action="store_true", help="probe imports, symbols and device memory")
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    return p


def parse(argv):
    # Keep offline help available. When present, the installed declarations
    # take precedence in both directions, without importing SGLang or Torch.
    if not argv:
        raise SystemExit("Run the worksheet .sh script with --help")
    config = Path(argv[0])
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if cfg.get("schema") != 2:
        raise SystemExit("expected a native module plan, regenerate this worksheet with --sglang-root")
    if cfg.get("dsa_choices") and any(v in ("-h", "--help") for v in argv[1:]):
        from module_models.glm_dsa import dsa_choices
        from module_source import installed_tree
        try:
            tree = installed_tree()
            if tree:
                cfg["dsa_choices"] = dsa_choices(tree)
                cfg["dsa_choice_source"] = str(tree.python / "sglang")
        except (ValueError, SyntaxError, ImportError) as exc:
            cfg["dsa_choice_source"] = f"the generated worksheet (installed options unavailable: {exc})"
    p = _parser(config, cfg)
    parse_args = getattr(p, "parse_intermixed_args", p.parse_args)
    args = parse_args(argv[1:])
    args.config = config
    if len(set(args.attention_backend or [])) > 1:
        p.error("conflicting attention backends")
    args.attention_backend = (args.attention_backend or [None])[0]
    if args.attention_backend and args.positional_backend and args.positional_backend != args.attention_backend:
        p.error("conflicting attention backends")
    args.requested_backend = args.attention_backend or args.positional_backend
    args.dsa_options = {}
    pair = getattr(args, "dsa_pair", None)
    parts = [v.strip() for v in pair.split(",")] if pair is not None else []
    if pair is not None and (args.positional_backend != "dsa" or len(parts) != 2 or not all(parts)):
        p.error("expected dsa PREFILL,DECODE with two nonempty values")
    for i, key in enumerate(DSA_FIELDS):
        values = getattr(args, key, None) or []
        if parts:
            values.append(parts[i])
        if not values:
            continue
        flag = "--" + key.replace("_", "-")
        if args.requested_backend not in (None, "dsa"):
            p.error(f"{flag} requires the dsa attention backend")
        if len(set(values)) != 1:
            p.error(f"conflicting values for {flag}")
        args.dsa_options[key] = values[0]
    if args.dsa_options:
        from module_models.glm_dsa import check_source_choices
        from module_source import installed_tree
        try:
            tree = installed_tree()
            check_source_choices(tree, args.dsa_options, choices=None if tree else cfg["dsa_choices"])
        except (NotImplementedError, ValueError, ImportError) as exc:
            p.error(str(exc))
    if min(args.warmup, args.profile_start_step) < 0 or min(args.rounds, args.repeat, args.profile_steps) < 1:
        p.error("invalid timing or profile window")
    if args.page_size is not None and args.page_size <= 0:
        p.error("--page-size must be positive")
    if args.row is not None and args.row <= 0:
        p.error("--row must be positive")
    root = args.config.resolve().parent
    if cfg.get("format") == "sizes" and args.one_chunk:
        p.error("each case already represents one block. Select --q-tokens or --all-cases")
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
    if args.dsa_options and "dsa" not in backends:
        p.error("DSA options require a DSA module")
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
                dsa_options=args.dsa_options,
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
