"""Inspect tensor input dumps without importing their original runtime.

Supports torch.save ZIP files containing tensors, tritonx FloatTensor specs,
scalar arguments, and compact constant tensors such as ``512xi32=1``.
Only explicitly supported pickle globals are decoded into local metadata types.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import pickle
import re
import struct
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path


DTYPES = {
    "bf16": ("bfloat16", 2), "f16": ("float16", 2),
    "f32": ("float32", 4), "f64": ("float64", 8),
    "f8_e4m3fn": ("float8_e4m3fn", 1), "f8_e5m2": ("float8_e5m2", 1),
    "i8": ("int8", 1), "i16": ("int16", 2),
    "i32": ("int32", 4), "i64": ("int64", 8), "bool": ("bool", 1),
}
STORAGES = {
    "IntStorage": ("int32", "i", 4), "LongStorage": ("int64", "q", 8),
    "ShortStorage": ("int16", "h", 2), "CharStorage": ("int8", "b", 1),
    "ByteStorage": ("uint8", "B", 1), "BoolStorage": ("bool", "?", 1),
    "FloatStorage": ("float32", "f", 4), "DoubleStorage": ("float64", "d", 8),
    "HalfStorage": ("float16", "e", 2), "BFloat16Storage": ("bfloat16", None, 2),
}


class FloatSpec(dict):
    """Local representation of a tritonx.replay.FloatTensor dictionary."""


@dataclass
class Storage:
    dtype: str
    format: str | None
    itemsize: int
    key: str
    size: int


@dataclass
class TensorSpec:
    storage: Storage
    offset: int
    shape: tuple
    stride: tuple


def rebuild_tensor(storage, offset, shape, stride, *unused):
    return TensorSpec(storage, offset, tuple(shape), tuple(stride))


class MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("tritonx.replay", "FloatTensor"): FloatSpec,
            ("torch._utils", "_rebuild_tensor_v2"): rebuild_tensor,
            ("torch._utils", "_rebuild_tensor"): rebuild_tensor,
            ("collections", "OrderedDict"): collections.OrderedDict,
        }
        if (module, name) in allowed:
            return allowed[module, name]
        if module == "torch" and name in STORAGES:
            return name
        raise ValueError(f"Unsupported pickle global {module}.{name}")

    def persistent_load(self, value):
        if not isinstance(value, tuple) or len(value) != 5 or value[0] != "storage":
            raise ValueError("Unsupported tensor storage reference")
        _, storage_type, key, location, size = value
        dtype, fmt, itemsize = STORAGES[storage_type]
        return Storage(dtype, fmt, itemsize, str(key), size)


def contiguous_stride(shape):
    strides = []
    stride = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    return list(reversed(strides))


def parse_type(type_str):
    match = re.fullmatch(r"((?:\d+x)*\d+)x([a-z0-9_]+)(?:=(.+))?", type_str)
    if match is None or match[2] not in DTYPES:
        raise ValueError(f"Unsupported tensor type {type_str!r}")
    shape = [int(dim) for dim in match[1].split("x")]
    dtype, itemsize = DTYPES[match[2]]
    result = {
        "kind": "tensor", "shape": shape, "dtype": dtype,
        "stride": contiguous_stride(shape), "bytes": math.prod(shape) * itemsize,
    }
    if match[3] is not None:
        result["fill"] = json.loads(match[3].lower())
    return result


def read_pt(path, *, metadata_only=False):
    """Return normalized arguments and raw bytes for actual saved tensors."""
    with zipfile.ZipFile(path) as archive:
        pickles = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise ValueError(f"Expected one data.pkl in {path}")
        prefix = pickles[0][:-len("data.pkl")]
        byteorder_name = prefix + "byteorder"
        byteorder = archive.read(byteorder_name).decode() if byteorder_name in archive.namelist() else "little"
        if byteorder != "little":
            raise ValueError("Only little-endian tensor storages are currently supported")
        loaded = MetadataUnpickler(io.BytesIO(archive.read(pickles[0]))).load()
        if not isinstance(loaded, dict) or not isinstance(loaded.get("inputs"), dict):
            raise ValueError(f"Expected a func_name/inputs dictionary in {path}")
        raw = {}

        def normalize(value, key):
            if isinstance(value, FloatSpec):
                spec = parse_type(value["type_str"])
                spec["seed"] = value["seed"]
                return spec
            if isinstance(value, TensorSpec):
                shape = list(value.shape)
                size = math.prod(shape) * value.storage.itemsize
                spec = {
                    "kind": "tensor", "shape": shape, "dtype": value.storage.dtype,
                    "stride": list(value.stride), "bytes": size, "saved": True,
                }
                if metadata_only:
                    return spec
                data = archive.read(prefix + "data/" + value.storage.key)
                if list(value.stride) != contiguous_stride(shape):
                    raise ValueError(f"Saved tensor {key} has unsupported noncontiguous storage")
                start = value.offset * value.storage.itemsize
                data = data[start:start + size]
                if len(data) != size:
                    raise ValueError(f"Truncated storage for {key}")
                raw[key] = data
                return spec
            if isinstance(value, str) and re.fullmatch(r"\d+(?:x\d+)*x[a-z0-9_]+=.+", value):
                return parse_type(value)
            if isinstance(value, dict):
                return {k: normalize(v, f"{key}.{k}") for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [normalize(v, f"{key}.{i}") for i, v in enumerate(value)]
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            raise ValueError(f"Unsupported input type at {key}")

        return loaded.get("func_name"), {k: normalize(v, k) for k, v in loaded["inputs"].items()}, raw


def integer_values(spec, data):
    formats = {"int32": "i", "int64": "q", "int16": "h", "int8": "b", "uint8": "B", "bool": "?"}
    if "fill" in spec:
        return [spec["fill"]] * math.prod(spec["shape"])
    fmt = formats[spec["dtype"]]
    return [value[0] for value in struct.iter_unpack("<" + fmt, data)]


def extract_pts(source, destination):
    """Extract only regular PT members, keeping paths beneath destination."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    with tarfile.open(source, "r:*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".pt"):
                continue
            # Reject POSIX traversal as well as Windows drives/backslashes.
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in member.name or ":" in member.name:
                raise ValueError(f"Invalid archive member path {member.name!r}")
            path = (destination / relative).resolve()
            if not path.is_relative_to(destination):
                raise ValueError(f"Archive member escapes output directory {member.name!r}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, path.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            paths.append(path)
    return sorted(paths)


def inspect(paths, function):
    records = []
    skipped = []
    for path in paths:
        func_name, inputs, raw = read_pt(path)
        if func_name != function:
            skipped.append(str(path))
            continue
        record = {"source": path.name, "inputs": inputs}
        if function == "decode_attention_fwd":
            ptr = integer_values(inputs["kv_indptr"], raw.get("kv_indptr"))
            batch = inputs["q"]["shape"][0]
            lengths = [ptr[i + 1] - ptr[i] for i in range(batch)]
            indices = integer_values(inputs["kv_indices"], raw.get("kv_indices"))
            if ptr[0] != 0 or ptr[batch] != len(indices) or min(lengths) <= 0:
                raise ValueError(f"Invalid active decode CSR in {path}")
            splits = integer_values(inputs["num_kv_splits"], raw.get("num_kv_splits"))
            if len(splits) < batch or min(splits[:batch]) < 1 or max(splits[:batch]) > inputs["max_kv_splits"]:
                raise ValueError(f"Invalid split counts in {path}")
            k_shape = inputs["k_buffer"]["shape"]
            slots = k_shape[0] * (inputs["page_size"] if len(k_shape) == 4 else 1)
            if min(indices) < 0 or max(indices) >= slots:
                raise ValueError(f"KV token slot out of bounds in {path}")
            record.update(batch=batch, kv_tokens=len(indices), sequence_lengths=lengths,
                          index_range=[min(indices), max(indices)],
                          split_counts=splits[:batch], split_values=sorted(set(splits[:batch])))
        record["path"] = str(path)
        records.append(record)
    if not records:
        raise ValueError(f"No {function} input dumps found")
    variants = {}
    for key in records[0]["inputs"]:
        unique = {}
        for record in records:
            value = record["inputs"][key]
            if isinstance(value, dict) and value.get("kind") == "tensor":
                value = {k: v for k, v in value.items() if k != "seed"}
            encoded = json.dumps(value, sort_keys=True)
            unique[encoded] = value
        variants[key] = {"unique_count": len(unique), "specifications": list(unique.values())}
    return {"function": function, "pt_count": len(paths), "matched_count": len(records),
            "skipped": skipped, "parameters": variants, "records": records}


def powers_and_max(maximum):
    result = []
    step = 1
    while step <= maximum:
        result.append(step)
        step *= 2
    if result[-1] != maximum:
        result.append(maximum)
    return result


def decode_signature(inputs):
    signature = {}
    for key, value in inputs.items():
        if key in ("kv_indices", "kv_indptr"):
            signature[key] = {"dtype": value["dtype"]}
        elif isinstance(value, dict) and value.get("kind") == "tensor":
            value = {k: v for k, v in value.items() if k not in ("seed", "bytes", "stride")}
            if key in ("q", "o", "attn_logits", "attn_lse", "num_kv_splits"):
                value = dict(value, shape=["batch", *value["shape"][1:]])
            signature[key] = value
        else:
            signature[key] = value
    return json.dumps(signature, sort_keys=True)


def export_decode_cases(report, directory):
    groups = collections.defaultdict(list)
    for record in report["records"]:
        groups[decode_signature(record["inputs"])].append(record)
    selected = []
    for group_id, signature in enumerate(sorted(groups), 1):
        batches = collections.defaultdict(list)
        for record in groups[signature]:
            batches[record["batch"]].append(record)
        observed_batches = sorted(batches)
        batch_targets = {observed_batches[0], observed_batches[-1]}
        for target in powers_and_max(observed_batches[-1]):
            batch_targets.add(next(b for b in observed_batches if b >= target))
        for batch in sorted(batch_targets):
            ordered = sorted(batches[batch], key=lambda r: (r["kv_tokens"], r["source"]))
            # Collapse duplicate invocations from repeated inferences/layers.
            states = {}
            for record in ordered:
                key = (tuple(record["sequence_lengths"]), tuple(record["split_counts"]))
                states.setdefault(key, record)
            ordered = list(states.values())
            base = ordered[0]["sequence_lengths"]
            steps = {}
            for record in ordered:
                deltas = {length - initial for length, initial in zip(record["sequence_lengths"], base)}
                if len(deltas) != 1:
                    raise ValueError("Decode lengths do not share a uniform progression. Inspect the report and define workload groups explicitly.")
                step = deltas.pop() + 1
                if step in steps and record["split_counts"] != steps[step]["split_counts"]:
                    raise ValueError("A decode state has multiple per-request split assignments. Define separate workload groups before sampling.")
                steps[step] = record
            for target in powers_and_max(max(steps)):
                actual = next(step for step in sorted(steps) if step >= target)
                record = steps[actual]
                label = f"step_{actual}"
                if len(groups) > 1 or len(batch_targets) > 1:
                    label = f"group_{group_id}_b{batch}_{label}"
                if any(case["name"] == label for case in selected):
                    continue
                selected.append(dict(name=label, step=actual, **record))

    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"function": report["function"], "scanned_count": report["matched_count"],
                "step_origin": "First observed sequence lengths, numbered 1", "cases": []}
    with zipfile.ZipFile(directory / "case_tensors.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for case in selected:
            _, inputs, raw = read_pt(case["path"])
            for key, data in raw.items():
                member = f"{case['name']}/{key}.bin"
                bundle.writestr(member, data)
                descriptor = inputs
                for part in key.split("."):
                    descriptor = descriptor[int(part)] if isinstance(descriptor, list) else descriptor[part]
                descriptor["data_member"] = member
            manifest["cases"].append({k: case[k] for k in ("name", "step", "source", "batch", "kv_tokens", "sequence_lengths") } | {"inputs": inputs})
    (directory / "recorded_cases.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PT file, directory, or tar archive (compression autodetected)")
    parser.add_argument("--function", default="decode_attention_fwd")
    parser.add_argument("--extract-dir", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--decode-cases-dir", type=Path)
    args = parser.parse_args()
    if args.source.is_dir():
        paths = sorted(args.source.rglob("*.pt"))
    elif args.source.suffix == ".pt":
        paths = [args.source]
    else:
        if args.extract_dir is None:
            parser.error("--extract-dir is required for archives")
        paths = extract_pts(args.source, args.extract_dir)
    report = inspect(paths, args.function)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.decode_cases_dir:
        if args.function != "decode_attention_fwd":
            parser.error("--decode-cases-dir requires --function decode_attention_fwd")
        manifest = export_decode_cases(report, args.decode_cases_dir)
        report["selected_cases"] = [{k: c[k] for k in ("name", "source", "batch", "kv_tokens")} for c in manifest["cases"]]
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Scanned {report['pt_count']} PT files, matched {report['matched_count']} {args.function} inputs")
    for case in report.get("selected_cases", []):
        print(f"{case['name']}: batch={case['batch']}, kv_indices=({case['kv_tokens']},)")


if __name__ == "__main__":
    main()
