"""Extract operator targets from a workbook and generate SGLang profiling scripts."""

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from read_workbook import read_workbook


TEMPLATE = Path(__file__).resolve().parents[1] / "assets" / "bench.sh.in"
SUPPORT_FILES = ("bench_one_batch_runner.py", "chunked_prefill.py", "capture_decode.py")
QWEN_FP8 = "Qwen/Qwen3.5-35B-A3B-FP8"
SEP = r"\s*(?:[:：=]\s*)?"
TOKEN_COUNT = r"(\d+[kK]?)(?![\w.])"
NUMBER = r"(\d+(?:\.\d+)?|\.\d+)(?![\d.])"
BOOLEAN = r"(true|false|yes|no|on|off|0|1)\b"
PRECISION = r"(mxfp[48]|fp8(?:[_ -]?e[45]m[23](?:fnuz|fn)?)?|bf16|bfloat16|fp16|float16|fp32|float32|auto)\b"
INTEGER_FIELDS = {
    "input_len",
    "output_len",
    "batch_size",
    "tp",
    "chunk_size",
    "prefill_full_tokens",
    "prefill_remainder_tokens",
    "gpus_per_node",
    "page_size",
    "physical_page_size",
    "profile_start_step",
    "prefix_cache",
}
BOOLEAN_FIELDS = {"pd_split", "dp_attention", "speculation"}
FIELD_PATTERNS = {
    "input_len": rf"(?:输入(?:长度)?|\binput[_ -]?len(?:gth)?\b){SEP}{TOKEN_COUNT}",
    "output_len": rf"(?:输出(?:长度)?|\boutput[_ -]?len(?:gth)?\b){SEP}{TOKEN_COUNT}",
    "batch_size": rf"(?:批大小|\bbatch(?:[_ -]?size)?\b|\bbs){SEP}{TOKEN_COUNT}",
    "tp": rf"\btp(?:[_ -]?size)?{SEP}{TOKEN_COUNT}",
    "chunk_size": rf"\b(?:chunked[_ -]?prefill[_ -]?size|prefill[_ -]?chunk[_ -]?tokens|chunk(?:[_ -]?size)?){SEP}{TOKEN_COUNT}",
    "gpus_per_node": rf"\bgpus[_ -]?per[_ -]?node\b{SEP}{TOKEN_COUNT}",
    "page_size": rf"(?:页大小|\bpage[_ -]?size\b){SEP}{TOKEN_COUNT}",
    "profile_start_step": rf"\bprofile[_ -]?start[_ -]?step\b{SEP}{TOKEN_COUNT}",
    "prefix_cache": rf"\bprefix[_ -]?cache\b{SEP}{TOKEN_COUNT}",
    "mem_fraction_static": rf"\b(?:memory[_ -]?ratio|mem[_ -]?fraction[_ -]?static)\b{SEP}{NUMBER}",
    "tpot_ms": rf"\btpot(?:\s+sla)?\s*(?:(?:<=|≤|<|:|=)\s*)?{NUMBER}\s*ms\b",
    "framework": rf"(?:框架|\bframework\b){SEP}([\w.-]+)",
    "model_path": rf"""(?:模型路径|\bmodel[_ -]?path\b){SEP}("[^"]+"|'[^']+'|[^\s，,;；]+)""",
    "backend": rf"(?:注意力后端|\battention[_ -]?backend\b|\bbackend\b){SEP}([\w-]+)",
    "model_dtype": rf"\b(?:model|compute)[_ -]?dtype\b{SEP}{PRECISION}",
    "kv_precision": rf"\b(?:kv(?:[_ -]?cache)?[_ -]?dtype|kv(?:[_ -]?cache)?(?:精度)?)\b{SEP}{PRECISION}",
    "attention_precision": rf"(?:attention[_ -]?dtype|attention\s*精度){SEP}{PRECISION}",
    "pd_split": rf"\b(?:pd[_ -]?split|pd[_ -]?disaggregation)\b{SEP}{BOOLEAN}",
    "dp_attention": rf"\b(?:enable[_ -]?dp[_ -]?attention|dpa)\b{SEP}{BOOLEAN}",
    "speculation": rf"\b(?:speculation|speculative[_ -]?decoding)\b{SEP}{BOOLEAN}",
}
TABLE_LABELS = {
    "模型名称": "model",
    "模型": "model",
    "model": "model",
    "model name": "model",
    "数据精度": "model_precision",
    "模型精度": "model_precision",
    "precision": "model_precision",
    "model precision": "model_precision",
    "model path": "model_path",
    "模型路径": "model_path",
    "batch size": "batch_size",
    "bs": "batch_size",
    "输入长度": "input_len",
    "input len": "input_len",
    "输出长度": "output_len",
    "output len": "output_len",
    "tp": "tp",
    "chunk size": "chunk_size",
    "chunked prefill size": "chunk_size",
    "prefill chunk tokens": "chunk_size",
    "page size": "page_size",
    "页大小": "page_size",
    "attention backend": "backend",
    "显存比例": "mem_fraction_static",
    "mem fraction static": "mem_fraction_static",
    "kv cache dtype": "kv_precision",
    "model dtype": "model_dtype",
}
SHARED_FIELDS = {
    "model",
    "model_path",
    "model_dtype",
    "model_precision",
    "input_len",
    "output_len",
    "mem_fraction_static",
    "framework",
    "kv_precision",
    "attention_precision",
    "backend",
    "prefix_cache",
    "pd_split",
    "dp_attention",
    "speculation",
    "gpus_per_node",
    "tpot_ms",
    "scenario_label",
}
OVERRIDES = {
    "model_path": "--model-path",
    "backend": "--backend",
    "page_size": "--page-size",
    "chunk_size": "--prefill-chunk-tokens",
    "profile_start_step": "--profile-start-step",
    "batch_size": "--batch-size",
    "input_len": "--input-len",
    "output_len": "--output-len",
    "tp": "--tp",
    "mem_fraction_static": "--mem-fraction-static",
    "kv_precision": "--kv-cache-dtype",
    "model_dtype": "--dtype",
}
ATTENTION_TYPES = {
    "attention", "full_attention", "linear_attention", "mha", "gqa", "mqa", "mla",
    "gdn", "gdn_chunk_delta", "gdn_fused_recurrent",
}
QKV_OPS = {"gqa_attention", "gqa_paged_attn"}
ATTENTION_OP = re.compile(
    r"^(?:(?:gqa|mqa|mha|mla)(?:_paged)?_(?:attention|attn)"
    r"|(?:flash|paged|scaled_dot_product)_(?:attention|attn)(?:_.*)?"
    r"|(?:gdn_)?(?:chunk_delta|fused_recurrent)(?:_gated_delta_rule)?)$",
    re.I,
)
PREFILL_STAGE_FIELDS = {
    "prefill_chunk": "prefill_full_tokens",
    "prefill_remainder": "prefill_remainder_tokens",
}
TOKEN_NORMS = {"attn_norm_fused_add", "ffn_norm", "final_norm"}
TOKEN_ID_DTYPES = {"i32", "i64", "int32", "int64", "long"}
DUMP_TARGET_SPEC = re.compile(
    r"(prefill|decode)(?:@([a-zA-Z0-9_-]+))?="
    r"([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*:[a-zA-Z_][a-zA-Z0-9_]*)"
    r"(?:,(power_of_2))?",
    re.IGNORECASE,
)
SAME_CALL = re.compile(r"同一次调用|这一次调用|same (?:run|call)", re.I)
RUN_IDENTITY_FIELDS = ("model", "model_path", "input_len", "output_len", "scenario_label")


def token_count(value):
    text = str(value).strip().lower()
    return int(text[:-1]) * 1024 if text.endswith("k") else int(text)


def normalize(field, value):
    text = str(value).strip()
    if field in INTEGER_FIELDS:
        return token_count(text)
    if field in BOOLEAN_FIELDS:
        if isinstance(value, bool):
            return value
        return text.lower() in {"true", "yes", "on", "1"}
    if field in {"mem_fraction_static", "tpot_ms"}:
        return float(text)
    if field in {"model_precision", "kv_precision", "attention_precision", "model_dtype"}:
        precision = re.sub(r"[_ -]+", "", text).lower().removeprefix("torch.")
        return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(precision, precision)
    if field in {"framework", "scenario_label", "backend"}:
        return text.lower()
    if field == "model_path" and len(text) >= 2 and text[0] in {"'", '"'} and text[-1] == text[0]:
        return text[1:-1]
    return text


def has_rank(shape, rank):
    return isinstance(shape, list) and len(shape) == rank and all(dim > 0 for dim in shape)


def observed_prefill_tokens(operator):
    shapes = operator["input_shapes"]
    dtypes = operator["input_dtypes"]
    if not shapes or len(shapes) != len(dtypes):
        return None
    op_name = operator["op_name"].casefold()
    if op_name in {"embedding_prefill", "embedding"}:
        names = [name.casefold() for name in operator.get("input_names", [])[:len(shapes)]]
        ids_index = next((i for i, name in enumerate(names) if name in {"input_ids", "token_ids", "indices"}), 0)
        ids, dtype = shapes[ids_index], dtypes[ids_index]
        if has_rank(ids, 1) and dtype.casefold().removeprefix("torch.") in TOKEN_ID_DTYPES:
            return ids[0]
    if len(shapes) >= 2:
        first, second = shapes[:2]
        if op_name in TOKEN_NORMS and operator["op_type"].casefold() in {"rms_norm", "rms_norm_fused_add"}:
            if has_rank(first, 2) and [first[1]] in shapes[1:]:
                return first[0]
        if op_name == "qkv_proj" and has_rank(first, 2) and has_rank(second, 2):
            if first[1] in second:
                return first[0]
        if op_name == "store_kv_cache" and any(
            has_rank(first, rank) and has_rank(second, rank) for rank in (2, 3)
        ) and first[0] == second[0]:
            return first[0]
    if len(shapes) < 3:
        return None
    q, k, v = shapes[:3]
    if op_name == "gqa_attention" and all(has_rank(shape, 4) for shape in (q, k, v)):
        if q[0] == 1 and k == v and k[0] == 1 and q[-1] == k[-1]:
            return q[2]
    if op_name == "gdn_chunk_delta" and all(has_rank(shape, 3) for shape in (q, k, v)):
        if q[0] == k[0] == v[0]:
            return q[0]
    return None


def physical_page_size(operator):
    # FlashAttention's named block_table identifies the concrete cache layout
    # [num_blocks, page_block_size, num_heads_k, head_size]. A logical K/V
    # sequence dimension alone cannot establish page size.
    if operator["op_name"].casefold() != "flash_attn_with_kvcache":
        return None
    operands = dict(zip(
        (name.casefold() for name in operator.get("input_names", [])),
        operator["input_shapes"],
    ))
    k_cache, v_cache = operands.get("k_cache"), operands.get("v_cache")
    if has_rank(k_cache, 4) and k_cache == v_cache and has_rank(operands.get("block_table"), 2):
        return k_cache[1]
    return None


def collect_facts(sheet):
    facts = {}

    def add(field, value, cell, origin=None):
        if value is None or not str(value).strip():
            return
        try:
            value = normalize(field, value)
        except ValueError:
            return
        entry = {"value": value, "sheet": sheet["name"], "cell": cell}
        if origin:
            entry["origin"] = origin
        facts.setdefault(field, []).append(entry)

    metadata = sheet["metadata"]
    for cell, value in metadata.items():
        text = str(value).strip()
        label = re.sub(r"[_-]", " ", text.rstrip(":：")).casefold()
        field = TABLE_LABELS.get(label)
        coord = re.fullmatch(r"([A-Z]+)(\d+)", cell)
        if field and coord:
            neighbor = f"{coord[1]}{int(coord[2]) + 1}"
            add(field, metadata.get(neighbor), neighbor)
        for field, pattern in FIELD_PATTERNS.items():
            for match in re.finditer(pattern, text, re.I):
                add(field, match[1], cell)
        for match in re.finditer(r"(?:^|/)\s*(s\d+)\s*(?=/|$)", text, re.I):
            add("scenario_label", match[1], cell)
        match = re.search(r"\bseqlen\s+(\d+[kK]?)\s*/\s*(\d+[kK]?)\b", text, re.I)
        if match:
            add("input_len", match[1], cell)
            add("output_len", match[2], cell)
        match = re.search(rf"attention\s*(?:和|与|及|and|/)\s*KV\s*(?:都是|均为|both)?{SEP}{PRECISION}", text, re.I)
        if match:
            add("attention_precision", match[1], cell)
            add("kv_precision", match[1], cell)
        match = re.search(r"\bmtp_param\s*=\s*([\"'])(.*?)\1", text, re.I)
        if match:
            add("speculation", bool(match[2]), cell)
        for field, pattern in (
            ("pd_split", r"(不分|不做|启用|采用|分离|分开|分)\s*PD\b"),
            ("dp_attention", r"(不开启?|关闭|禁用|开启?|启用)\s*DPA\b"),
            ("speculation", r"(不开启?|关闭|禁用|开启?|启用)\s*投机"),
        ):
            match = re.search(pattern, text, re.I)
            if match:
                add(field, not match[1].startswith(("不", "关闭", "禁用")), cell)
        if re.search(r"(?:一|1)\s*张?卡\s*(?:一|1)\s*(?:个)?实例", text):
            add("tp", 1, cell)
        if "prefill 按照最大吞吐" in text.casefold():
            add("prefill_policy", "max_throughput", cell)
    for op in sheet["operators"]:
        stage = re.sub(r"[\s-]+", "_", op["stage"].casefold())
        if stage == "prefill_remainer":
            stage = "prefill_remainder"
        if field := PREFILL_STAGE_FIELDS.get(stage):
            add(field, observed_prefill_tokens(op), op["shape_cell"], "shape")
        add("physical_page_size", physical_page_size(op), op["shape_cell"], "physical_layout")
    return facts


def evidence_locations(evidence):
    return ", ".join(dict.fromkeys(f'{entry["sheet"]}!{entry["cell"]}' for entry in evidence))


def field_value(field, evidence, overrides, errors):
    if field in overrides:
        return overrides[field]
    values = {entry["value"] for entry in evidence}
    if len(values) > 1:
        values_text = ", ".join(sorted(map(str, values)))
        source = evidence_locations(evidence)
        flag = OVERRIDES.get(field)
        remedy = f"；请用 {flag} 指定该值" if flag else ""
        errors.append(f"{field} 有冲突值 ({values_text})，来源 {source}{remedy}")
        return None
    return next(iter(values), None)


def same_run_facts(left, right):
    for field in RUN_IDENTITY_FIELDS:
        left_values = {str(entry["value"]).casefold() for entry in left.get(field, [])}
        right_values = {str(entry["value"]).casefold() for entry in right.get(field, [])}
        if left_values and right_values and left_values.isdisjoint(right_values):
            return False
    return True


def evidence_values(evidence):
    return {entry["value"] for entry in evidence}


def resolve_chunk_size(evidence, overrides, errors, notes):
    declared = evidence.get("chunk_size", [])
    observed = evidence.get("prefill_full_tokens", [])
    combined = [*declared, *observed]
    if combined:
        evidence["chunk_size"] = combined
    chunk = field_value("chunk_size", observed or declared, overrides, errors)
    if "chunk_size" in overrides:
        origin = f"--prefill-chunk-tokens={chunk}"
        disagrees = [entry for entry in combined if entry["value"] != chunk]
    elif observed and chunk is not None:
        origin = f"shape {chunk}（{evidence_locations(observed)}）"
        disagrees = [entry for entry in declared if entry["value"] != chunk]
    else:
        return chunk
    if disagrees:
        values = ", ".join(map(str, sorted(evidence_values(disagrees))))
        notes.append(f"分块预算采用 {origin}，表中另有 {values}，来源 {evidence_locations(disagrees)}。")
    return chunk


def resolve_fields(sheet, index, facts, phases, overrides, errors, notes):
    own = facts[index]
    peer_indices = [other_index for other_index in range(len(facts)) if other_index != index]
    peers = [facts[other_index] for other_index in peer_indices]
    identity = {str(entry["value"]).casefold() for entry in own.get("model", [])}
    if identity:
        peers = [
            peer for peer in peers
            if not peer.get("model")
            or identity.intersection(str(entry["value"]).casefold() for entry in peer["model"])
        ]
    same_call = any(SAME_CALL.search(str(text)) for text in sheet["metadata"].values())
    shared = SHARED_FIELDS | ({"batch_size", "tp"} if same_call else set())
    evidence = dict(own)
    for other in peers:
        for field in shared - own.keys():
            if field in other:
                evidence.setdefault(field, []).extend(other[field])

    matched_indices = [
        other_index for other_index in peer_indices if same_run_facts(own, facts[other_index])
    ]
    if "page_size" not in evidence:
        metadata_pages = [entry for other_index in matched_indices for entry in facts[other_index].get("page_size", [])]
        if metadata_pages:
            evidence["page_size"] = metadata_pages
    if same_call and phases[index] == "decode":
        for other_index in matched_indices:
            if phases[other_index] != "prefill":
                continue
            other = facts[other_index]
            for field in ("chunk_size", *PREFILL_STAGE_FIELDS.values()):
                if field in other:
                    evidence[field] = [*evidence.get(field, ()), *other[field]]

    physical = evidence.get("physical_page_size", [])
    if same_call and not physical:
        physical = [
            entry for other_index in matched_indices for entry in facts[other_index].get("physical_page_size", [])
        ]
        if physical:
            evidence["physical_page_size"] = physical

    observed_fields = {*PREFILL_STAGE_FIELDS.values(), "physical_page_size", "chunk_size", "backend"}
    values = {
        field: field_value(field, evidence.get(field, []), overrides, errors)
        for field in sorted(evidence.keys() | overrides.keys())
        if field not in observed_fields
    }
    for field in PREFILL_STAGE_FIELDS.values():
        observations_by_value = evidence_values(evidence.get(field, []))
        if len(observations_by_value) == 1:
            values[field] = observations_by_value.pop()
        elif observations_by_value:
            notes.append(f"{field} 有多个实测标记 {sorted(observations_by_value)}，来源 {evidence_locations(evidence[field])}。")
    chunk = resolve_chunk_size(evidence, overrides, errors, notes)
    if chunk is not None:
        values["chunk_size"] = chunk
    workbook_backends = evidence_values(evidence.get("backend", []))
    if len(workbook_backends) == 1:
        values["backend"] = workbook_backends.pop()
    elif workbook_backends:
        notes.append(f"原表记录了多个后端 {sorted(workbook_backends)}，来源 {evidence_locations(evidence['backend'])}。")
    return values, evidence


def resolve_page_size(values, evidence, overrides, notes):
    if "page_size" in overrides:
        return values["page_size"], "override"
    if "page_size" in evidence:
        return values["page_size"], "metadata"
    physical = evidence.get("physical_page_size", [])
    pages = {entry["value"] for entry in physical}
    if len(pages) == 1:
        evidence["page_size"] = physical
        return pages.pop(), "physical_layout"
    if pages:
        notes.append(f"已识别物理 cache 布局记录了多个页大小 {sorted(pages)}，请用 --page-size 指定。")
    notes.append("表中页大小缺失或无法确定，按默认假设 64 生成。可用 --page-size 或 PAGE_SIZE 覆盖。")
    return 64, "default"


def phase_of(sheet, errors):
    phases = set()
    for operator in sheet["operators"]:
        stage = operator["stage"].casefold()
        for phase in ("prefill", "decode"):
            if stage.startswith(phase):
                phases.add(phase)
    if not phases:
        name = sheet["name"].casefold()
        if "prefill" in name or "预填充" in name:
            phases.add("prefill")
        if "decode" in name or "解码" in name:
            phases.add("decode")
    if len(phases) != 1:
        errors.append("无法从 stage 列或 tab 名确定唯一的 prefill/decode 阶段")
        return None
    return phases.pop()


def attention_rows(operators):
    attention = []
    for operator in operators:
        op_name = operator["op_name"].strip().casefold()
        op_type = operator["op_type"].strip().casefold()
        if op_type not in ATTENTION_TYPES and not ATTENTION_OP.fullmatch(op_name):
            continue
        shapes = operator["input_shapes"]
        dtypes = operator["input_dtypes"]
        names = operator.get("input_names")
        if not isinstance(shapes, list) or not isinstance(dtypes, list):
            continue
        if len(shapes) != len(dtypes) or (names and len(names) != len(shapes)):
            continue
        if names is None and op_name in QKV_OPS and len(shapes) == 3:
            names = ["Q", "K", "V"]
        names = names or [str(i) for i in range(1, len(shapes) + 1)]
        attention.append({
            "row": operator["row"],
            "stage": operator["stage"],
            "module": operator["module"],
            "op_name": operator["op_name"],
            "op_type": operator["op_type"],
            "inputs": [
                {"name": name, "shape": shape, "dtype": dtype}
                for name, shape, dtype in zip(names, shapes, dtypes)
            ],
            "source": {
                "input_shapes": operator["shape_cell"],
                "input_dtypes": operator["dtype_cell"],
            },
        })
    return attention


def gqa_operands(row):
    if row["op_name"].casefold() not in QKV_OPS:
        return None
    by_name = {item["name"].casefold(): item for item in row["inputs"]}
    if not {"q", "k", "v"} <= by_name.keys():
        return None
    return by_name["q"], by_name["k"], by_name["v"]


def decode_targets(attention):
    targets = []
    for row in attention:
        operands = gqa_operands(row)
        if operands is None:
            continue
        q, k, v = (item["shape"] for item in operands)
        if (
            all(isinstance(shape, list) and len(shape) == 4 for shape in (q, k, v))
            and q[2] == 1
            and k == v
            and q[0] == k[0]
            and isinstance(k[2], int)
        ):
            targets.append({"batch_size": q[0], "kv_length": k[2], "row": row["row"]})
    return targets


def cli_dtype(value, *, kv=False):
    aliases = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
        "fp32": "float32",
        "float32": "float32",
        "auto": "auto",
    }
    if kv:
        aliases.update({
            "fp8e4m3": "fp8_e4m3", "fp8e4m3fn": "fp8_e4m3",
            "fp8e4m3fnuz": "fp8_e4m3", "float8e4m3fn": "fp8_e4m3",
            "float8e4m3fnuz": "fp8_e4m3", "fp8e5m2": "fp8_e5m2", "mxfp8": "mxfp8",
            "float8e5m2": "fp8_e5m2",
        })
    return aliases.get(value)


def resolve_kv(values, attention, evidence, errors, notes):
    requested = values.get("kv_precision")
    from_rows = set()
    for row in attention:
        operands = gqa_operands(row)
        if operands:
            from_rows.update(
                cli_dtype(normalize("kv_precision", item["dtype"]), kv=True)
                for item in operands[1:]
            )
    configured = cli_dtype(requested, kv=True)
    if configured:
        if from_rows - {configured, None} and configured != "auto":
            notes.append("KV 配置和 GQA 输入 dtype 存在差异，按算子入口的实测 dtype 核对。")
        return configured
    if len(from_rows) == 1 and None not in from_rows:
        resolved = next(iter(from_rows))
        if requested in {None, "fp8"} and (requested != "fp8" or resolved.startswith("fp8_")):
            return resolved
    if requested or len(from_rows) > 1:
        locations = evidence_locations(evidence.get("kv_precision", [])) or "GQA 算子行"
        errors.append(f"无法从 {locations} 确定 KV cache dtype，请用 --kv-cache-dtype 指定")
    return None


def resolve_step(values, evidence, targets, errors, notes):
    step = values.get("profile_start_step")
    prompt = values.get("input_len")
    output = values.get("output_len")
    lengths = {item["kv_length"] for item in targets}
    if step is None and len(lengths) == 1 and prompt is not None:
        length = next(iter(lengths))
        step = length - prompt - 1
        notes.append(
            f"按 GQA 第 {', '.join(str(item['row']) for item in targets)} 行 KV 长度 "
            f"{length} 是有效长度推导采样步 {step}，通过 cache_seqlens 确认。"
        )
    elif step is None and not lengths and output is not None and output >= 2:
        step = (output - 1) // 2
        notes.append(f"表中缺少可用于推导的 GQA KV 长度，采样步采用 decode 循环中点 {step}。")
    elif step is None:
        errors.append("没有唯一的 decode KV 长度或显式采样步，请用 --profile-start-step 指定")
    if step is not None and output is not None and not 0 <= step < output - 1:
        source = evidence_locations(evidence.get("profile_start_step", []))
        errors.append(f"采样步 {step} 超出输出长度 {output} 的 decode 范围{f'，来源 {source}' if source else ''}")
    if step is not None and prompt is not None and lengths:
        active_length = prompt + step + 1
        if lengths - {active_length}:
            notes.append(f"采样步 {step} 对应有效 KV 长度 {active_length}，表内目标为 {sorted(lengths)}。")
    return step


def model_defaults(values, evidence, errors, notes):
    model = values.get("model") or ""
    precision = values.get("model_precision")
    candidate = bool(re.fullmatch(r"qwen3\.5-35b-a3b(?:-fp8)?", model, re.I))
    candidate &= precision == "fp8" or model.casefold().endswith("-fp8")
    model_path = values.get("model_path")
    if not model_path:
        if candidate:
            model_path = QWEN_FP8
            notes.append("模型路径采用同名官方 FP8 checkpoint，可用 MODEL_PATH 覆盖。")
        elif re.fullmatch(r"[\w.-]+/[\w.-]+", model):
            model_path = model
        else:
            source = evidence_locations(evidence.get("model", []))
            errors.append(f"缺少可加载的模型路径{f'，模型来源 {source}' if source else ''}，请用 --model-path 指定")
    dtype = values.get("model_dtype")
    if dtype is None and model_path == QWEN_FP8:
        dtype = "bfloat16"
    if dtype is not None and cli_dtype(dtype) is None:
        source = evidence_locations(evidence.get("model_dtype", []))
        errors.append(f"无法映射模型计算 dtype {dtype}{f'，来源 {source}' if source else ''}，请用 --dtype 指定")
    return model_path, cli_dtype(dtype)


def require_settings(values, evidence, errors):
    optional = {"page_size", "chunk_size"}
    for field in ("tp", "batch_size", "input_len", "output_len", "mem_fraction_static", "page_size", "chunk_size"):
        value = values.get(field)
        if value is None:
            if field not in optional and field not in evidence:
                errors.append(f"缺少 {field}，请用 {OVERRIDES[field]} 指定")
            continue
        if field == "chunk_size":
            valid = value >= 0
        else:
            valid = value > 0 and (field != "mem_fraction_static" or value <= 1)
        if not valid:
            source = evidence_locations(evidence.get(field, []))
            errors.append(f"{field}={value} 超出范围{f'，来源 {source}' if source else ''}")


def shape_notes(sheet, stage, values, evidence, overrides, attention, targets, notes):
    if not attention:
        notes.append("本 tab 未找到可识别的 attention 算子行。")
    if values.get("chunk_size"):
        notes.append("bench_one_batch 使用分块 prefill。整块与尾块以运行时记录的 token 数核对。")
    if stage == "prefill":
        batch_source = evidence.get("batch_size", [])
        if (
            "batch_size" not in overrides and batch_source
            and all(entry["sheet"] != sheet["name"] for entry in batch_source)
        ):
            notes.append(f'Prefill 名义 batch size 取自同次调用 {evidence_locations(batch_source)}。')
    batch = values.get("batch_size")
    if batch is not None and any(item["batch_size"] != batch for item in targets):
        notes.append(f"运行 batch {batch} 与表内 GQA batch 不一致。")
    for active, label in (
        (values.get("pd_split"), "PD 分离"),
        (values.get("dp_attention"), "DPA"),
        (values.get("speculation"), "投机解码"),
        ((values.get("prefix_cache") or 0) > 0, "prefix cache 命中"),
    ):
        if active:
            notes.append(f"工作簿记录 {label}。此脚本采集单批基线，该设置待单独复现。")
    if values.get("framework") not in {None, "sglang"}:
        notes.append(f'原框架为 {values["framework"]}，此脚本采集 SGLang 基线。')
    if any(gqa_operands(row) for row in attention):
        notes.append("按算子入口核对 Q/K/V dtype。分页 K/V 的物理布局需结合有效长度与页表核对。")
    if overrides.get("backend") == "fa3" and any(gqa_operands(row) for row in attention):
        notes.append("本地 DAS fa3 在 gfx938 的 FP8 KV 路径可能把 BF16 Q 转成 FP8，请核对 kernel 输入。")
    notes.append("本脚本尚未在目标设备实测。trace 缺少对应算子输入时，shape/dtype 仍待验证。")


def plan_sheet(sheet, index, facts, phases, overrides, dump_targets):
    errors = list(sheet.get("errors", []))
    notes = []
    stage = phase_of(sheet, errors)
    values, evidence = resolve_fields(sheet, index, facts, phases, overrides, errors, notes)
    values["page_size"], page_source = resolve_page_size(values, evidence, overrides, notes)
    attention = attention_rows(sheet["operators"])
    targets = decode_targets(attention) if stage == "decode" else []
    if stage == "decode" and "batch_size" not in values:
        batches = {item["batch_size"] for item in targets}
        if len(batches) == 1:
            values["batch_size"] = next(iter(batches))
            notes.append(f"Decode batch size 取自 GQA 的 Q 第一维 {values['batch_size']}。")
    model_path, dtype = model_defaults(values, evidence, errors, notes)
    kv_dtype = resolve_kv(values, attention, evidence, errors, notes)
    if stage != "decode":
        step = None
    else:
        step = resolve_step(values, evidence, targets, errors, notes)
    require_settings(values, evidence, errors)
    shape_notes(sheet, stage, values, evidence, overrides, attention, targets, notes)
    expected_full = values.get("prefill_full_tokens")
    expected_remainder = values.get("prefill_remainder_tokens")
    changed_geometry = any(
        field in overrides and evidence_values(evidence.get(field, [])) != {overrides[field]}
        for field in ("batch_size", "input_len")
    )
    source_chunk = evidence.get("prefill_full_tokens") or evidence.get("chunk_size", [])
    changed_chunk = (
        "chunk_size" in overrides and evidence_values(source_chunk) != {overrides["chunk_size"]}
    )
    if values.get("chunk_size") in (0, None) or changed_geometry or changed_chunk:
        # Preserve the observations in parameters and sources. Only enforce
        # the original chunk geometry when running the original workload.
        expected_full = expected_remainder = None
    capture_targets = [target for target_stage, target in dump_targets if target_stage == stage]
    backend = overrides.get("backend") or "triton"
    if values.get("backend") not in (None, backend):
        notes.append(f"原表后端为 {values['backend']}，默认运行后端为 {backend}。")
    return {
        "sheet": sheet["name"],
        "stage": stage,
        "metadata": sheet["metadata"],
        "parameters": values,
        "sources": evidence,
        "overrides": overrides,
        "operators": sheet["operators"],
        "attention": attention,
        "capture_targets": capture_targets,
        "notes": notes,
        "errors": errors,
        "settings": {
            "MODEL_DEFAULT": model_path,
            "DTYPE_DEFAULT": dtype,
            "KV_DTYPE_DEFAULT": kv_dtype,
            "TARGET_DEFAULT": backend,
            "DUMP_TARGETS_DEFAULT": json.dumps(capture_targets, separators=(",", ":")),
            "LOAD_FORMAT_DEFAULT": "dummy",
            "TP_DEFAULT": values.get("tp"),
            "MEM_FRACTION_DEFAULT": values.get("mem_fraction_static"),
            "BATCH_DEFAULT": values.get("batch_size"),
            "INPUT_DEFAULT": values.get("input_len"),
            "OUTPUT_DEFAULT": values.get("output_len"),
            "STAGE": stage,
            "STEP_DEFAULT": step,
            "PAGE_DEFAULT": values.get("page_size"),
            "PAGE_SOURCE": page_source,
            "PREFILL_TOKENS_DEFAULT": values.get("chunk_size"),
            "EXPECTED_PREFILL_FULL": expected_full,
            "EXPECTED_PREFILL_REMAINDER": expected_remainder,
            "DISABLE_RADIX": int(values.get("prefix_cache") == 0),
        },
    }


def filename_stem(name):
    stem = re.sub(r"[^\w-]+", "_", name, flags=re.UNICODE).strip("_") or "sheet"
    if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", stem, re.I):
        stem = f"sheet_{stem}"
    return stem


def sheet_comments(workbook, plan):
    lines = [
        f'来源 {workbook.name} / {plan["sheet"]}',
        "工作簿运行参数",
    ]
    for key, value in plan["parameters"].items():
        if value is None:
            continue
        if key in plan["overrides"] and key != "backend":
            source = OVERRIDES[key]
        else:
            source = evidence_locations(plan["sources"].get(key, []))
        lines.append(f"{key}={value}" + (f" ({source})" if source else ""))
    lines.append("Attention 输入")
    for row in plan["attention"]:
        inputs = ", ".join(f'{item["name"]}={item["shape"]} {item["dtype"]}' for item in row["inputs"])
        source = " / ".join(str(value) for value in row["source"].values())
        lines.append(f'第 {row["row"]} 行 {row["stage"]} {row["op_name"]} {source} {inputs}'.strip())
    lines.extend(plan["notes"])
    return "\n".join(f"# {line}" for item in lines for line in item.splitlines())


def render_script(workbook, plan, stem, template):
    trace_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{workbook.stem}_{stem}").strip("_.-")
    settings = dict(plan["settings"], PROFILE_PREFIX=trace_name or f"sglang_{plan['stage']}")
    assignments = "\n".join(
        f"{key}={shlex.quote('' if value is None else str(value))}" for key, value in settings.items()
    )
    replacements = {"@SETTINGS@": assignments, "@SOURCE_COMMENTS@": sheet_comments(workbook, plan)}
    return re.sub(r"@(?:SETTINGS|SOURCE_COMMENTS)@", lambda match: replacements[match[0]], template)


def write_script(path, script):
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            temp.write(script)
        temp_path.chmod(0o755)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def parse_dump_target(value):
    match = DUMP_TARGET_SPEC.fullmatch(value)
    if match is None:
        raise argparse.ArgumentTypeError("use STAGE[@BACKEND]=MODULE:FUNCTION[,power_of_2], with prefill or decode")
    stage, backend, target, sampling = match.groups()
    stage = stage.lower()
    if sampling and stage != "decode":
        raise argparse.ArgumentTypeError("power_of_2 sampling requires a decode target")
    return stage, {
        "backend": backend.lower() if backend else None,
        "target": target,
        "sampling": sampling.lower() if sampling else "all",
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inspect", action="store_true", help="Print the per-tab plans as JSON without writing scripts.")
    parser.add_argument(
        "--dump-target", action="append", type=parse_dump_target, default=[],
        metavar="STAGE[@BACKEND]=MODULE:FUNCTION[,power_of_2]",
        help="Save inputs of this explicit callable. Repeat to add targets. power_of_2 is for decode only.",
    )
    for field, flag in OVERRIDES.items():
        type_ = int if field in INTEGER_FIELDS else float if field == "mem_fraction_static" else str
        parser.add_argument(flag, dest=field, type=type_)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sheets = read_workbook(args.workbook)
        if not sheets:
            raise ValueError("工作簿没有工作表")
        overrides = {
            field: normalize(field, getattr(args, field))
            for field in OVERRIDES if getattr(args, field) is not None
        }
        facts = [collect_facts(sheet) for sheet in sheets]
        phases = [phase_of(sheet, []) for sheet in sheets]
        missing_phases = sorted({stage for stage, _ in args.dump_target} - set(phases))
        if missing_phases:
            raise ValueError(f"采集目标没有对应工作表，缺少阶段 {', '.join(missing_phases)}")
        plans = [plan_sheet(sheet, index, facts, phases, overrides, args.dump_target) for index, sheet in enumerate(sheets)]
        if args.inspect:
            print(json.dumps(plans, ensure_ascii=False, indent=2))
            return 0
        if any(plan["errors"] for plan in plans):
            for plan in plans:
                for error in plan["errors"]:
                    print(f'{plan["sheet"]}: {error}', file=sys.stderr)
            return 2
        template = TEMPLATE.read_text(encoding="utf-8")
        support = {name: (TEMPLATE.parent / name).read_text(encoding="utf-8") for name in SUPPORT_FILES}
        output = args.output_dir or Path("output") / filename_stem(args.workbook.stem)
        output.mkdir(parents=True, exist_ok=True)
        for name, source in support.items():
            write_script(output / name, source)
        used = set()
        for plan in plans:
            base_stem = filename_stem(plan["sheet"])
            stem = base_stem
            suffix = 2
            while stem.casefold() in used:
                stem = f"{base_stem}_{suffix}"
                suffix += 1
            used.add(stem.casefold())
            destination = output / f"{stem}.sh"
            write_script(destination, render_script(args.workbook, plan, stem, template))
            print(destination.resolve())
    except (OSError, ValueError) as exc:
        print(f"{args.workbook}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
