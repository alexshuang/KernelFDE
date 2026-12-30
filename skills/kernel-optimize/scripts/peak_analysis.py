"""Per-dispatch useful work, executed work and distinct peak references."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path


# Bytes/us / 1000 = decimal GB/s. FLOPs/us / 1e6 = TFLOP/s.
MEMORY = {"hbm_read", "hbm_write"}
MATRIX = {"bf16_matmul": ("BF16", "bf16"), "fp16_matmul": ("F16", "f16")}
RESOURCES = MEMORY | MATRIX.keys() | {"fp8_matmul", "fp32_vector"}
BOUND = {"memory": "访存受限", "compute": "计算受限", "mixed": "混合受限", "unknown": "证据不足"}
ADVICE = {"continue": "继续优化", "deprioritize": "降低优先级", "stop": "停止优化"}


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _text(item, key):
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing performance field: {key}")
    return " ".join(value.split())


def _number(rows, name, unit):
    cells = [row[2] for row in rows if len(row) == 3 and row[:2] == [name, unit]]
    if len(cells) == 1:
        try:
            value = float(cells[0])
        except ValueError:
            return None
        if _positive(value):
            return value
    return None


def _executed(kind, rows, us):
    """Use only byte counters for HBM. OP counts may include VALU: cross-check the MMOP rate."""
    if kind in MEMORY:
        field = "L2_Fabric-HBM " + ("Read" if kind == "hbm_read" else "Write")
        return _number(rows, field, "Bytes"), None
    if kind in MATRIX:
        dtype, suffix = MATRIX[kind]
        ops = _number(rows, f"{dtype} OPs", "OPs")
        rate = _number(rows, f"MMOP FLOPs({dtype})", "GFLOPs/s")
        if ops and rate and math.isclose(ops / us / 1000, rate, rel_tol=1e-4, abs_tol=0.01):
            return ops, _number(rows, f"mmop_flops_{suffix}_pop", "%")
    if kind == "fp32_vector":
        ops = _number(rows, "F32 OPs", "OPs")
        rate = _number(rows, "VALU FLOPs(F32)", "GFLOPs/s")
        if ops and rate and math.isclose(ops / us / 1000, rate, rel_tol=1e-4, abs_tol=0.01):
            # The combined VALU percentage may include other types.
            return ops, None
    return None, None


def _resource(kind, work, us, peak, spec, device, rows):
    memory = kind in MEMORY
    unit, factor = ("GB/s", 1000) if memory else ("TFLOP/s", 1e6)
    rate = work / us / factor
    executed, pop = _executed(kind, rows, us)
    result = dict(work=work, unit=unit, effective=rate)
    if executed:
        result.update(executed=executed, hardware=executed / us / factor)
    if peak.get("status") == "ok":
        measured = peak["bandwidth_gb_s" if memory else "tflops"]
        result.update(measured_peak=measured, measured_pct=100 * rate / measured,
                      ideal_us=work / factor / measured)
        if executed:
            result["hardware_measured_pct"] = 100 * result["hardware"] / measured
        if "origin" in peak:
            result["origin"] = peak["origin"]
    else:
        result["gap"] = peak.get("reason", "无匹配实测峰值")
    if spec is not None:
        if (not isinstance(spec, dict) or spec.get("unit") != unit or not _positive(spec.get("value"))
                or not device or spec.get("hardware_id") != device):
            raise ValueError(f"Invalid theoretical reference, unit or hardware for {kind}")
        result.update(theoretical_peak=spec["value"], theoretical_source=_text(spec, "source"),
                      theoretical_pct=100 * rate / spec["value"])
        if executed:
            result["hardware_theoretical_pct"] = 100 * result["hardware"] / spec["value"]
    elif pop:
        # POP is rounded. Do not reconstruct an authoritative device specification from it.
        result.update(theoretical_source=f"XCompute mmop_flops_{MATRIX[kind][1]}_pop 估算",
                      hardware_theoretical_pct=pop, theoretical_pct=pop * work / executed)
    return result


def _roof(resources, field):
    times = {"memory": [], "compute": []}
    for kind, row in resources.items():
        if field not in row:
            return None
        times["memory" if kind in MEMORY else "compute"].append(row[field])
    # One-sided and overlapping paths: never sum read and write bandwidth or utilization.
    maxima = {side: max(values, default=0) for side, values in times.items()}
    dominant = "mixed" if maxima["memory"] == maxima["compute"] else max(maxima, key=maxima.get)
    return dict(**maxima, dominant=dominant, pct=max(maxima.values()))


def evaluate(durations, models, peaks, device, counters):
    """Bind each model to exactly one dispatch and require coverage of every timed row."""
    if not isinstance(models, list) or not models:
        raise ValueError("performance must be a nonempty list of dispatch models")
    result = []
    seen = set()
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("Invalid performance model")
        kernel = _text(model, "kernel")
        matches = [i for i, row in enumerate(durations) if row["kernel"] == kernel and all(
            str(row.get(k)) == str(model[k]) for k in ("dispatch", "row", "path") if k in model)]
        if len(matches) != 1 or matches[0] in seen:
            raise ValueError(f"Ambiguous, missing or duplicate performance dispatch: {kernel}")
        seen.add(matches[0])
        row = durations[matches[0]]
        work, specs = model.get("work"), model.get("theoretical", {})
        if (not isinstance(work, dict) or not isinstance(specs, dict) or not specs.keys() <= work.keys()
                or not all(isinstance(entry, dict) for entry in specs.values())
                or _text(model, "bound") not in BOUND or _text(model, "advice") not in ADVICE):
            raise ValueError("Invalid performance work, reference, bound or advice")
        item = {**row, "bound": _text(model, "bound"), "advice": _text(model, "advice"),
                "basis": _text(model, "basis"), "reason": _text(model, "reason")}
        rows = counters.get(kernel, [])
        resources = {}
        for kind, amount in work.items():
            if not _positive(amount) or (kind not in RESOURCES and kind not in specs):
                raise ValueError(f"Invalid work or missing custom reference: {kind}")
            resources[kind] = _resource(kind, amount, row["duration_us"], peaks.get(kind, {}),
                                        specs.get(kind), device, rows)
        item["resources"] = resources
        if resources:
            item["measured_roof"] = _roof(resources, "measured_pct")
            item["theoretical_roof"] = _roof(resources, "theoretical_pct")
        result.append(item)
    if len(seen) != len(durations):
        raise ValueError("Each dispatch needs a work model or an explicit evidence gap")
    return result


def reference_root(root: Path):
    parent = root.parent if root.name == "baseline" else (
        root.parent.parent if root.parent.name == "candidates" else root)
    return parent if (parent / "round.json").is_file() else root


def analyze(root: Path, run, durations, models, read_csv):
    from round_peaks import load_peaks
    from hardware_peaks import hardware_id

    reference = {}
    peaks = {}
    device = None
    try:
        device = hardware_id(run["environment"].get("device"))
        data = load_peaks(reference_root(root), run)
    except (ValueError, OSError) as exc:
        reference["gap"] = " ".join(str(exc).split())
    else:
        peaks = data["metrics"]
        reference = {key: data[key] for key in (
            "path", "source", "run_id", "build_id", "timestamp_utc", "sha256")}
    counts = Counter(row["kernel"] for row in durations)
    counters, evidence = {}, {}
    files = {}
    for path in (root / "output").glob("*_metrics_xcd_*.csv"):
        name, _, xcd = path.stem.rpartition("_metrics_xcd_")
        if xcd.isdigit():
            files.setdefault(name, []).append((xcd, path))
    for row in durations:
        kernel = row["kernel"]
        if counts[kernel] != 1 or len(files.get(kernel, ())) != 1:
            continue
        xcd, file = files[kernel][0]
        if "xcd" not in row or row["xcd"] == xcd:
            path = file.relative_to(root).as_posix()
            counters[kernel] = read_csv(path)
            evidence[kernel] = path
    return dict(hardware_id=device, reference=reference, counters=evidence,
                dispatches=evaluate(durations, models, peaks, device, counters))


def markdown(analysis):
    ref = analysis["reference"]
    lines = [f"### 峰值分析 · {analysis['hardware_id'] or '设备未核实'}"]
    if "gap" in ref:
        lines.append(f"同机峰值不可用，{ref['gap']}。")
    else:
        lines.append(f"同机微基准 `{ref['path']}`（{ref['source']}，运行 `{ref['run_id']}`，"
                     f"SHA-256 `{ref['sha256'][:12]}`）。")
    for item in analysis["dispatches"]:
        label = "dispatch " + item["dispatch"] if item.get("dispatch") else f"row {item['row']}"
        lines.append(f"**{BOUND[item['bound']]} · `{item['kernel']}` · {label}**")
        lines.append(item["basis"])
        table = ["| 资源 | 有效吞吐 | 有效 / 理论 | 有效 / 同机 | 同机峰值 | 理想 µs | 硬件吞吐 | 硬件 / 理论 | 硬件 / 同机 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        notes = []
        for kind, row in item["resources"].items():
            def number(key):
                if key not in row:
                    return "—"
                return f"{row[key]:.2f}" + ("%" if key.endswith("_pct") else "")
            fields = ("effective", "theoretical_pct", "measured_pct", "measured_peak", "ideal_us",
                      "hardware", "hardware_theoretical_pct", "hardware_measured_pct")
            table.append(f"| {kind} ({row['unit']}) | " + " | ".join(map(number, fields)) + " |")
            if "theoretical_source" in row:
                value = f"{row['theoretical_peak']:g} {row['unit']} " if "theoretical_peak" in row else ""
                notes.append(f"{kind} 理论参照来自 {value}{row['theoretical_source']}。")
            if "origin" in row:
                notes.append(f"{kind} 沿用运行 `{row['origin']['run_id']}` 的有效测量。")
            if "gap" in row:
                notes.append(f"{kind} 同机参照缺失，{row['gap']}。")
        if item["resources"]:
            lines.append("\n".join(table))
        for key, name in (("theoretical_roof", "理论"), ("measured_roof", "同机实测")):
            roof = item.get(key)
            if roof:
                notes.append(f"按{name}上限，主要约束为{BOUND[roof['dominant']]}，有效占比 {roof['pct']:.2f}%。")
            else:
                notes.append(f"{name}综合占比暂不可算。")
        if any("—" in row for row in table):
            notes.append("表中 — 表示缺少同口径证据。")
        lines.append("".join(notes))
        lines.append(f"**建议{ADVICE[item['advice']]}**。{item['reason']}")
    return "\n\n".join(lines)
