"""Compile Excel rows into portable, single-device SGLang module workloads."""
import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

# These two symbols also form the public reader API of standalone-triton-op.
from module_workbook import collect_facts
from read_workbook import WorkbookError, read_workbook


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def parse_dump_target(text):
    match = re.fullmatch(
        r"(prefill|decode)(?:@(triton|fa3|dsa|dsv4))?=([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*):"
        r"([A-Za-z_]\w*)(?:,(power_of_2|all))?", text)
    if not match:
        raise argparse.ArgumentTypeError("expected stage[@backend]=module:function[,power_of_2]")
    stage, backend, module, function, sampling = match.groups()
    return dict(stage=stage, backend=backend, module=module, function=function,
                sampling=sampling or "all")


def filename_stem(name):
    stem = re.sub(r"[^A-Za-z0-9_\-\u3400-\u9fff]+", "_", name.strip().lower()).strip("_")
    if not stem or re.fullmatch(r"(?:con|prn|aux|nul|com\d|lpt\d|result)", stem):
        raise ValueError(f"unsafe or empty worksheet name {name!r}")
    return stem


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def emit(directory, sheets):
    directory.mkdir(parents=True, exist_ok=True)
    template = (ASSETS / "module.sh.in").read_text(encoding="utf-8")
    for file in sorted(ASSETS.glob("module*.py")) + sorted((ASSETS / "module_models").glob("*.py")):
        dest = directory / file.relative_to(ASSETS)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(file, dest)
    for sheet in sheets:
        name = sheet["stem"]
        script = directory / (name + ".sh")
        script.write_bytes(template.replace("@STEM@", name).replace("\r\n", "\n").encode())
        script.chmod(0o755)
        (directory / (name + ".json")).write_text(
            json.dumps(sheet, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8")


def compile_book(path, args, tree):
    from module_models.glm_dsa import dsa_choices
    from module_plan import plan_workbook
    from module_native import bind
    from module_schedule import prefill_selection, size_selection

    sheets = plan_workbook(path, rank=args.rank, chunk_tokens=args.prefill_chunk_tokens,
                           op_types=args.op_type)
    names = set()
    # Freeze the public group before any runtime filters, worker grouping or
    # backend selection. Sheet-local g1 identifiers restart on every sheet.
    public_groups = {}
    for sheet in sheets:
        variant = sheet.get("variant", "")
        stem = sheet["stage"] + "_shape" if variant else filename_stem(sheet["sheet"])
        if (variant, stem) in names:
            raise ValueError(f"{path.name}: colliding worksheet stems: {stem}")
        names.add((variant, stem))
        targets = [t for t in args.dump_target if t["stage"] == sheet["stage"]]
        sheet.update(schema=2, stem=stem, workbook=path.name, seed=args.seed,
                     directory_package=args.workbook.is_dir() or bool(variant),
                     capture_attention=args.capture_attention, dump_targets=targets)
        cases = sheet["cases"]
        if tree is not None and any(c["family"] in ("glm", "hy4") for c in cases):
            sheet["dsa_choices"] = dsa_choices(tree)
        if len({c["id"] for c in cases}) != len(cases):
            raise ValueError(f"{path.name}/{stem}: duplicate case ID")
        for c in cases:
            c["public_group"] = public_groups.setdefault((variant, stem, c["group"]), len(public_groups))
            if args.page_size is not None:
                c.update(page_size=args.page_size, page_size_source="override")
            c["source"] = f"{path.name}/{sheet['sheet']}"
            c["script_stem"] = stem
            bind(c, tree)
        if variant or sheet["stage"] == "prefill":
            chosen = size_selection(cases) if variant else prefill_selection(cases)
            for c in cases:
                c["default_selected"] = c["id"] in chosen
    return sheets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workbook", type=Path, help="workbook.xlsx or directory")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--inspect", action="store_true", help="print the full plan only")
    p.add_argument("--sglang-root", type=Path, default=os.getenv("SGLANG_ROOT"),
                   help="SGLang project used for native module resolution (or SGLANG_ROOT)")
    p.add_argument("--sglang-ref", help="Git revision in --sglang-root, defaults to working tree")
    p.add_argument("--capture-attention", action="store_true")
    p.add_argument("--op-type", action="append", help="match operator name or type (repeatable)")
    p.add_argument("--dump-target", action="append", type=parse_dump_target, default=[])
    p.add_argument("--rank", type=int, default=0, help="original logical rank")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--prefill-chunk-tokens", type=int)
    p.add_argument("--page-size", type=int)
    args = p.parse_args(argv)
    if args.rank < 0 or (args.page_size is not None and args.page_size <= 0):
        p.error("rank must be nonnegative and page size must be positive")
    source = args.workbook.resolve()
    files = sorted(f for f in source.iterdir() if f.is_file() and f.suffix.lower() == ".xlsx"
                   and not f.name.startswith("~$")) if source.is_dir() else [source]
    if not files or any(not f.is_file() or f.suffix.lower() != ".xlsx" for f in files):
        p.error("expected at least one .xlsx file")
    if not args.sglang_root and (args.sglang_ref or not args.inspect):
        p.error("provide --sglang-root or SGLANG_ROOT to bind the native SGLang classes")
    dest = args.output_dir or (Path("output") / (source.stem + "_native"))
    manifest, workloads = [], []
    try:
        sys.path.insert(0, str(ASSETS))
        from module_source import SourceTree
        tree = SourceTree(args.sglang_root, args.sglang_ref) if args.sglang_root else None
        books = [(file, compile_book(file, args, tree)) for file in files]
        if args.inspect:
            print(json.dumps([s for _, sheets in books for s in sheets], ensure_ascii=False, indent=2))
            return 0
        if len({p.stem.casefold() for p in files}) != len(files):
            raise ValueError("workbook directory names collide")
        extra = []
        for file, sheets in books:
            package = dest / file.stem if source.is_dir() else dest
            for variant in dict.fromkeys(s.get("variant", "") for s in sheets):
                emit(package / variant, [s for s in sheets if s.get("variant", "") == variant])
            for s in sheets:
                folder = package / s.get("variant", "")
                base = dict(workbook=file.name, sheet=s["sheet"], stage=s["stage"],
                            script=(folder / (s["stem"] + ".sh")).relative_to(dest).as_posix())
                manifest.append(dict(base, cases=len(s["cases"]),
                                     default_cases=sum(c.get("default_selected", True) for c in s["cases"]),
                                     unsupported=sum(bool(c.get("unsupported_reason")) for c in s["cases"]),
                                     sources=sum(len(c["targets"]) for c in s["cases"] if not c["derived"])))
                for c in s["cases"]:
                    native = c["native"]
                    src = native.get("source", {})
                    workloads.append(dict(base, case_id=c["id"], module=c["module"], phase=c["phase"],
                                          default_selected=c.get("default_selected", True),
                                          rank=c["rank"], row=c["row"], derived=c["derived"],
                                          native_class=native.get("class_name"), path=src.get("path"),
                                          default_backend=c["default_backend"],
                                          backend_reason=c["default_backend_reason"],
                                          backend_sha256=native.get("backend_source", {}).get("sha256"),
                                          revision=src.get("revision"), sha256=src.get("sha256"),
                                          targets=" ".join(map(str, c["targets"])), group=c["group"],
                                          public_group=c["public_group"],
                                          reason=c.get("unsupported_reason") or ""))
                    if s.get("format") == "sizes":
                        extra = ["variant", "source_stage", "logical_layer", "input_len", "batch",
                                 "q_tokens", "history_len", "shape_cell", "dtype_cell",
                                 "logical_shapes", "logical_dtypes", "index_strategy"]
                        workloads[-1].update({k: c.get(k, "") for k in extra})
        fields = ["workbook", "sheet", "stage", "script"]
        write_csv(dest / "manifest.csv", manifest, fields + ["cases", "default_cases", "sources", "unsupported"])
        write_csv(dest / "workloads.csv", workloads, fields + [
            "case_id", "module", "phase", "rank", "row", "derived", "targets", "group", "public_group",
            "default_selected",
            "native_class", "path", "revision", "sha256", "default_backend", "backend_reason",
            "backend_sha256", "reason"] + extra)
        shutil.copyfile(ASSETS / "module_usage.md", dest / "README.md")
        shutil.copyfile(Path(__file__).with_name("verify_module.py"), dest / "verify_module.py")
    except (OSError, ValueError, WorkbookError) as exc:
        p.error(str(exc))
    defaults = sum(r["default_cases"] for r in manifest)
    print(f"{len(books)} workbooks, {len(manifest)} scripts, {len(workloads)} module cases "
          f"({defaults} selected by default) in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
