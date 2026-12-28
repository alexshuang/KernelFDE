"""Materialize request metadata on the host, independently of GPU availability."""
import os
import random
import re
from collections import defaultdict

from module_specs import estimate, layer_spec
from module_native import SPARSE_PAGES, rejection, resolve_backend


def size_selection(cases, all_cases=False):
    """Choose actual, distinct per-rank sizes, independently of Excel row order."""
    if all_cases:
        return {c["id"]: "explicit size selection" for c in cases}
    groups = defaultdict(lambda: defaultdict(list))
    for c in cases:
        key = (c["input_len"], c["module"], c["phase"], c["source_stage"], c["rank"])
        axis = c["q_tokens"] if c["stage"] == "prefill" else c["batch"]
        groups[key][axis].append(c["id"])
    selected = {}
    for sizes in groups.values():
        values = sorted(sizes)
        for index, reason in ((0, "minimum"), (len(values) // 2, "upper median"), (-1, "maximum")):
            # Same query count with a different measured prefix remains a
            # separate workload. Never average two observed sizes.
            for cid in sizes[values[index]]:
                selected.setdefault(cid, reason + " per-rank size")
    return selected


def _filter_sizes(cfg, args):
    cases = cfg["cases"]
    axis = "q_tokens" if cfg["stage"] == "prefill" else "batch"
    selected = getattr(args, "q_tokens" if axis == "q_tokens" else "bs", None)
    length = getattr(args, "input_len", None)
    filtered = [c for c in cases if (length is None or length == c["input_len"])
                and (not args.module or c["module"] == args.module)
                and (not args.phase or c["phase"] == args.phase)
                and (not args.row or args.row in c["targets"])]
    matches = [c for c in filtered if selected is None or selected == c[axis]]
    if not matches:
        raise ValueError(f"no matching case. Input lengths: {sorted({c['input_len'] for c in cases})}. "
                         f"Available {axis} for these filters: {sorted({c[axis] for c in filtered})}")
    return size_selection(matches, getattr(args, "all_cases", False) or selected is not None or args.row)


def _prefill_depth(case):
    # The sparse attention K axis is a window/top-k width, not a KV depth.
    if case["family"] in ("v4", "glm"):
        return case.get("history_len")
    return case.get("kv_len")


def prefill_selection(cases, row=None, one_chunk=False):
    """Choose worksheet rows before scheduling. Keep the original plans intact for --row."""
    selected = {}
    layouts = defaultdict(dict)
    for case in cases:
        cid = case["id"]
        if row is not None:
            if row in case["targets"] and not case["derived"]:
                selected[cid] = "explicit row"
            continue
        if one_chunk:
            selected[cid] = "first chunk of every source row"
            continue
        stage = re.sub(r"[\s-]+", "_", case.get("source_stage", "").casefold())
        depth = _prefill_depth(case)
        shapes = case.get("logical_shapes")
        if stage.startswith(("prefill_remainder", "prefill_remainer")):
            selected[cid] = "remainder"
        elif not stage.startswith(("prefill_chunk", "prefill_pp_stage")):
            selected[cid] = "standalone row"
        elif not depth or not shapes or not case.get("chunks"):
            # Retain rows without depth evidence, including unsupported cases.
            selected[cid] = "no explicit full KV depth"
        elif case.get("short_final_slice"):
            # Kimi's short terminal slice is labelled Prefill_Chunk as well.
            selected[cid] = "short final slice"
        else:
            layout = (case["group"], case["module"], case.get("pp_stage"), case.get("rank"),
                      case.get("layout"), tuple(shapes[0]), case.get("dtype"), case.get("kv_dtype"))
            layouts[layout].setdefault(depth, cid)
    for depths in layouts.values():
        keys = sorted(depths)
        if len(keys) == 1:
            selected[depths[keys[0]]] = "single KV depth"
            continue
        selected[depths[keys[0]]] = "minimum KV depth"
        if len(keys) > 2:
            selected[depths[keys[len(keys) // 2]]] = "upper median KV depth"
        selected[depths[keys[-1]]] = "maximum KV depth"
    return selected


def _prefill_step(case, items, first):
    """One actual packed chunk per row. A middle index can straddle two requests."""
    if first or len(items) == 1:
        return items[0], "first chunk" if first else "only chunk"
    batch, _, width, _ = case["logical_shapes"][0]
    depth = _prefill_depth(case)

    def score(step):
        queries, starts = step["query_lens"], step["position_lens"]
        matching_q = len(queries) == batch and all(q == width for q in queries)
        matching_kv = depth and all(p + q == depth for p, q in zip(starts, queries))
        return (not matching_q, abs(len(queries) - batch), not matching_kv,
                abs(2 * starts[0] - case["input_len"]), step["chunk_index"])

    chosen = min(items, key=score)
    q_differs, _, kv_differs, _, _ = score(chosen)
    layout = "packed Q" if q_differs else "matching Q"
    position = "nearest prompt midpoint by prefix" if kv_differs else "matching KV depth"
    return chosen, f"{layout}, {position}"


def steps(case, rounds, seed, first=0):
    # Sparse tensor widths (e.g. DSA top-k 2048, V4 SWA 128) describe the
    # attention selection. The native indexer still addresses the full history.
    sparse = case["family"] in ("v4", "glm", "hy4")
    if case["phase"] == "prefill":
        for ix, chunk in enumerate(case["chunks"]):
            step = dict(chunk, round=ix, substep=0, accepted=[])
            if sparse:
                step["prefix_lens"] = list(step["position_lens"])
            yield step
        return
    batch, length = case["batch"], case["q_len"]
    draft = case.get("draft_tokens") or 0
    # Match the observed KV length on the first call of each source row.
    # Some workbooks report inconsistent depths across the target and draft.
    if sparse:
        # Indexer/HCA-derived length includes this call. If no full depth
        # was recorded, start after the original prompt instead.
        history = case.get("history_len")
        initial = case["input_len"] if history is None else history - length
        if initial < 0:
            raise ValueError("sparse history shorter than the current query")
    else:
        initial = max(0, case["kv_len"] - length)
    positions = [initial] * batch
    rng = random.Random(seed)
    for ix in range(first + rounds):
        accepted = []
        for _ in range(batch):
            if case.get("format") == "sizes" and case.get("accept_length") is not None:
                mean = min(draft + 1, max(1, case["accept_length"]))
                accepted.append(int(mean) + int(rng.random() < mean - int(mean)))
                continue
            n = 1
            while n <= draft and rng.random() < (case.get("accept_probability") or 0):
                n += 1
            accepted.append(n)
        if ix >= first:
            for sub in range(case["substeps"]):
                bases = [p + sub for p in positions]
                yield dict(round=ix, substep=sub, query_lens=[length] * batch,
                           prefix_lens=list(bases), position_lens=bases, accepted=accepted)
        positions = [p + count for p, count in zip(positions, accepted)]


def requested_targets(cfg, backend, case):
    targets = []
    if cfg["capture_attention"]:
        from module_capture import attention_targets
        targets += attention_targets(backend, case["phase"], case["family"], case)
    targets += [t for t in cfg["dump_targets"] if t["backend"] in (None, backend)]
    return targets


def build_groups(cfg, args):
    groups = defaultdict(list)
    # Older single-sheet plans have only local group names.
    local_groups = {}
    requested = getattr(args, "requested_backend", getattr(args, "backend", None))
    first = getattr(args, "one_chunk", False)
    selected = None
    if cfg.get("format") == "sizes":
        selected = _filter_sizes(cfg, args)
    elif cfg["stage"] == "prefill":
        selected = prefill_selection(cfg["cases"], args.row, first)
    for c in cfg["cases"]:
        ordinal = local_groups.setdefault(c["group"], len(local_groups))
        if selected is not None and c["id"] not in selected:
            continue
        if args.row and (args.row not in c["targets"] or c["derived"]):
            continue
        if args.module and args.module != c["module"] or args.phase and args.phase != c["phase"]:
            continue
        c = dict(c)
        c.setdefault("public_group", ordinal)
        c["source_group"] = c["group"]
        if selected is not None:
            c["selection_reason"] = selected[c["id"]]
        if args.page_size:
            c.update(page_size=args.page_size, page_size_source="runtime")
        backend, selection, conflict = resolve_backend(c, requested)
        c.update(backend=backend, requested_backend=requested, backend_reason=selection)
        if backend == "dsa" and not conflict:
            c.update(getattr(args, "dsa_options", {}))
            if c["family"] == "hy4" and any(
                val.startswith("triton") for val in getattr(args, "dsa_options", {}).values()
            ):
                conflict = "HYV4 learnable sink requires native FlashMLA DSA. Omit sub-backend overrides."
            elif c.get("dsa_prefill_backend") == "triton_sparse_mla":
                # DAS checks this at construction, even for a decode-only workload.
                if c.get("dsa_decode_backend") == "triton" or c["q_heads"] > 32:
                    conflict = ("triton_sparse_mla requires CUDA SM90+ and at most 32 Q heads "
                                f"per rank (this case has {c['q_heads']}). DSA triton requires "
                                "ROCm/HIP. On HCU use dsa triton,triton.")
        if backend == "dsv4" and os.getenv("SGLANG_HACK_FLASHMLA_BACKEND") == "triton":
            from module_models.deepseek_v4 import TRITON_TARGET
            c["hcu_flashmla_target"] = TRITON_TARGET
        reason = conflict or rejection(c, backend)
        page = SPARSE_PAGES.get(backend)
        if reason:
            c["unsupported_reason"] = reason
        elif page and c.get("page_size") is None:
            c.update(page_size=page, page_size_source=f"DAS {backend}")
        if not c.get("unsupported_reason"):
            try:
                c["spec"] = layer_spec(c)
                items = list(steps(c, args.rounds, args.seed))
                if not items:
                    raise ValueError("no forwards in schedule")
                if c["phase"] == "prefill":
                    chosen, reason = _prefill_step(c, items, first)
                    # A standalone forward starts at round zero. Its worksheet
                    # index remains independent, even for a later packed chunk.
                    chosen["round"] = 0
                    items = [chosen]
                    c.update(selected_chunk_index=chosen["chunk_index"], batch=len(chosen["query_lens"]),
                             q_len=max(chosen["query_lens"]), query_lens=chosen["query_lens"],
                             prefix_lens=chosen["prefix_lens"], position_lens=chosen["position_lens"])
                    c["selection_reason"] += f", {reason}"
                if args.profile and cfg["stage"] == "decode":
                    begin = args.profile_start_step
                    end = begin + args.profile_steps
                    if end > c["output_len"] or end > 100000:
                        raise ValueError("profiler window exceeds output length")
                    if end > args.rounds:
                        items.extend(steps(c, end - max(args.rounds, begin), args.seed,
                                           first=max(args.rounds, begin)))
                for step in items:
                    q, p = step["query_lens"], step["prefix_lens"]
                    if not q or min(q) < 1 or len(q) != len(p) or min(p) < 0:
                        raise ValueError("invalid per-request lengths")
                    step["measure"] = c["phase"] == "prefill" or step["round"] < args.rounds
                    step["profile"] = args.profile and (c["phase"] == "prefill" or
                        args.profile_start_step <= step["round"] < args.profile_start_step + args.profile_steps)
                c["steps"] = items
                # Distinct module geometries must not share a model instance.
                native = c["native"]
                key = (backend, c.get("page_size"), c["group"], native["module"], native["class_name"],
                       native["source"]["sha256"], tuple(c["spec"].items()))
            except (KeyError, TypeError, ValueError) as exc:
                c["unsupported_reason"] = str(exc)
        if c.get("unsupported_reason"):
            key = ("unsupported", c["id"])
        groups[key].append(c)
    if not groups:
        raise ValueError("no matching case. Check --module, --phase, --row or the selected operators")
    for index, cases in enumerate(groups.values()):
        for c in cases:
            c["runtime_group"] = index
        if cases[0].get("unsupported_reason"):
            continue
        all_steps = [s for c in cases for s in c["steps"]]
        capacity = dict(
            max_tokens=max(sum(s["prefix_lens"]) + sum(s["query_lens"]) for s in all_steps),
            max_queries=max(sum(s["query_lens"]) for s in all_steps),
            max_requests=max(len(s["query_lens"]) for s in all_steps),
            max_context=max(max(a + b for a, b in zip(s["query_lens"], s["position_lens"]))
                            for s in all_steps))
        if cases[0].get("shared_prefix_tokens"):
            page = cases[0]["page_size"]
            # max_tokens remains the logical bound for validating the batch.
            # Reuse only the fully cached pages common to every request.
            required = []
            for c in cases:
                common = c["shared_prefix_tokens"]
                if common % page:
                    raise ValueError(f"{c['id']}: shared prefix is not page aligned")
                for step in c["steps"]:
                    if common > min(step["prefix_lens"]):
                        raise ValueError(f"{c['id']}: shared pages exceed available history")
                    slots = common + sum((p + q - common + page - 1) // page * page
                                         for p, q in zip(step["prefix_lens"], step["query_lens"]))
                    required.append(max(slots, c.get("pool_tokens", 0)))
            capacity["physical_tokens"] = max(required)
        for c in cases:
            c.update(capacity)
            c["memory"] = estimate(c)
            targets = requested_targets(cfg, c["backend"], c) if args.dump or args.profile else []
            c["targets_to_capture"] = targets if args.dump else []
            # Profile scope selection is independent of TritonX availability.
            c["profile_targets"] = list(targets) if args.profile else []
    return list(groups.values())


def summary(cases, idx):
    return {"worker": idx, "module": cases[0]["module"], "backend": cases[0]["backend"], "cases": [
        {**({k: c[k] for k in ("variant", "input_len", "batch", "q_tokens", "logical_layer",
                               "index_strategy", "chunk_kind", "source_rows", "model_precision",
                               "parallel", "speculative", "accept_length", "shared_prefix_tokens",
                               "physical_tokens", "pool_tokens") if k in c}
             if c.get("format") == "sizes" else {}),
         **{k: c[k] for k in (
            "id", "row", "derived", "targets", "phase", "rank", "memory", "unsupported_reason",
            "runtime_group", "source_group", "public_group", "module",
            "logical_shapes", "logical_dtypes", "shape_cell", "dtype_cell", "source_stage",
            "q_heads", "kv_heads", "head_dim", "v_dim", "hidden_size", "kv_len", "page_size",
            "kv_dtype", "differences", "max_queries", "max_requests", "max_context", "max_tokens",
            "native", "requested_backend", "backend", "backend_reason", "page_size_source",
            "dsa_prefill_backend", "dsa_decode_backend",
            "history_len", "history_source", "hcu_flashmla_target", "selected_chunk_index",
            "query_lens", "prefix_lens", "selection_reason"
        ) if k in c}, "forwards": len(c.get("steps", [])),
         "targets_to_capture": list(dict.fromkeys(t["function"] for t in c.get("targets_to_capture", []))),
         "profile_targets": [t["function"] for t in c.get("profile_targets", [])],
         "launch_scopes": [t["module"] + ":" + t["function"]
                           for t in c.get("targets_to_capture", []) if t.get("trace_launches")],
         "capture_candidates": c.get("targets_to_capture", [])}
        for c in cases]}
