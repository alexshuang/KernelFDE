"""Check native configuration lookups before publishing a fixed-candidate round."""

from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import pickle
import re
import sys
from zipfile import BadZipFile


directory = Path(__file__).resolve().parent
helpers = directory / "baseline"
if not (helpers / "profile_workspace.py").is_file():
    helpers = directory.parents[1] / "standalone-triton-op" / "scripts"
sys.path.insert(0, str(helpers))
from inspect_kernel_inputs import contiguous_stride, read_pt
import profile_workspace as workspace


ENTRY = "decode_attention_fwd"
GROUPED_KERNEL = "_fwd_grouped_kernel_stage1"
REDUCE_KERNEL = "_fwd_kernel_stage2"
REQUIRED = {"num_warps", "num_stages"}
EXTRA = {"num_ctas", "waves_per_eu", "matrix_instr_nonkdim", "kpack"}

NATIVE_FUNCTIONS = {
    "get_gpu_label": '''
from triton.runtime import driver
target = driver.active.get_current_target()
device = torch.cuda.current_device()
num_cu = torch.cuda.get_device_properties(device).multi_processor_count
return f"{target.arch}_cu{num_cu}"
''',
    "_load_configs": '''
configs = {}
files = sorted(_CONFIG_DIR.glob("*-device=*.json"))
files.extend(sorted(_CONFIG_DIR.glob("*/*-device=*.json")))
for path in files:
    kernel_name, label = path.stem.split("-device=", 1)
    if "=" in label:
        continue
    configs[kernel_name, label] = json.loads(path.read_text(encoding="utf-8"))["config"]
return configs
''',
    "_get_key": '''
return str(tuple(str(arg.dtype) if isinstance(arg, torch.Tensor) else arg
                 for arg in args if arg is not None))
''',
    "_get_config": '''
if not _CONFIGS:
    return None
config = _CONFIGS.get((kernel_name, get_gpu_label()), {}).get(key)
if not isinstance(config, dict):
    return None
required = _REQUIRED_CONFIG_OPTIONS
if kernel_name in _STAGE1_KERNELS:
    required = required | {"BLOCK_N"}
if required <= config.keys() <= required | _EXTRA_CONFIG_OPTIONS and all(
    type(option) is int for option in config.values()
):
    return config
return None
''',
}

NATIVE_GLOBALS = '''
_is_hip = is_hip()
_CONFIG_DIR = Path(__file__).resolve().parent / "config"
_CONFIGS = _load_configs()
_STAGE1_KERNELS = {"_fwd_kernel_stage1", "_fwd_grouped_kernel_stage1"}
_REQUIRED_CONFIG_OPTIONS = {"num_warps", "num_stages"}
_EXTRA_CONFIG_OPTIONS = {"num_ctas"}
if _is_hip:
    _EXTRA_CONFIG_OPTIONS |= {"waves_per_eu", "matrix_instr_nonkdim", "kpack"}
_kv_layout_hcu_fa = get_bool_env_var("SGLANG_KV_LAYOUT_HCU_FA", default="true")
'''

VALUE_HEAD_DIM = '''
if _kv_layout_hcu_fa and v_buffer.ndim == 4:
    Lv = v_buffer.shape[-2]
else:
    Lv = v_buffer.shape[-1]
'''

FUSION_GUARD = "_can_fuse_grouped_single_split"
FUSION_ROUTE = f'''
fuse = {FUSION_GUARD}(
    q, k_buffer, v_buffer, o, attn_logits, attn_lse, kv_indptr, kv_indices,
    num_kv_splits, max_kv_splits, forced_kv_splits, page_size, has_mla,
    use_pdl, sinks, score_mod, aux_tensors,
)
if fuse:
    return
'''
FUSION_GUARD_BODY = '''
if not (
    _is_hip and _kv_layout_hcu_fa and q.is_cuda
    and get_gpu_label() == "gfx938_cu72"
    and max_kv_splits == 1 and forced_kv_splits == 0 and page_size == 64
    and not has_mla and not use_pdl and sinks is None and score_mod is None and aux_tensors is None
    and q.ndim == 3 and q.shape[-1] == 128 and o.shape == q.shape
    and k_buffer.ndim == v_buffer.ndim == 4
    and k_buffer.shape[-2:] == (64, 128) and v_buffer.shape[-2:] == (128, 64)
    and k_buffer.shape[1] == v_buffer.shape[1] and q.shape[1] == 4 * v_buffer.shape[1]
    and q.dtype == o.dtype == torch.bfloat16
    and k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn
    and attn_logits.dtype == attn_lse.dtype == torch.float32
    and attn_logits.shape == (q.shape[0], q.shape[1], 1, 128)
    and attn_lse.shape == (q.shape[0], q.shape[1], 1)
    and o.is_contiguous() and attn_logits.is_contiguous() and attn_lse.is_contiguous()
):
    return False
read_tensors = (q, k_buffer, v_buffer, kv_indptr, kv_indices, num_kv_splits)
storage_ranges = []
for tensor in (*read_tensors, o, attn_logits, attn_lse):
    if tensor.device != q.device or tensor.layout != torch.strided:
        return False
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    storage_ranges.append((start, start + storage.nbytes()))
for index in range(len(read_tensors), len(storage_ranges)):
    start, end = storage_ranges[index]
    if any(start < other_end and other_start < end for other_start, other_end in storage_ranges[:index]):
        return False
return True
'''
FUSION_KERNEL_ARGUMENTS = {
    "FUSE_SINGLE_SPLIT": "fused_output is not None",
    "Fused_O": "fused_output",
    "stride_fused_ob": "fused_output.stride(0) if fused_output is not None else 0",
    "stride_fused_oh": "fused_output.stride(1) if fused_output is not None else 0",
    "fused_v_scale": "fused_v_scale",
}
V_SPECIALIZATION_SETUP = '''
v_full_pages = not has_mla and _can_load_full_v_pages(v_buffer, page_size, kv_head_num, head_num)
specialize_v = (
    fused_output is not None
    and v_full_pages
    and max_kv_splits == 1
    and config.get("BLOCK_N") == 64
    and Lv == BLOCK_DV
)
v_scatter_flags = torch.empty((batch,), dtype=torch.int32, device=q.device) if specialize_v else None
'''
V_SPECIALIZATION_ARGUMENTS = {
    "V_Scatter_Flags": "v_scatter_flags",
    "V_SPECIALIZATION": "v_specialization",
    "V_FULL_PAGES": "v_full_pages",
    "PAGE_SIZE": "page_size",
    "BLOCK_DV": "BLOCK_DV",
    "Lv": "Lv",
}


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(nodes) != 1:
        raise ValueError(f"Unsupported native configuration contract: expected one {name} function")
    return nodes[0]


def _body(node: ast.FunctionDef) -> list:
    return node.body[1:] if ast.get_docstring(node) is not None else node.body


def _require_statements(node, source: str) -> None:
    statements = [ast.dump(stmt) for stmt in node.body]
    expected_body = ast.parse(source).body
    for expected in expected_body:
        if statements.count(ast.dump(expected)) != 1:
            name = getattr(node, "name", "module")
            raise ValueError(f"Unsupported native configuration contract in {name}: {ast.unparse(expected)}")
    expected_writes = _writes(expected_body)
    actual_writes = _writes(node.body)
    if any(actual_writes[name] != count for name, count in expected_writes.items()):
        raise ValueError(f"Unexpected reassignment in native configuration contract for {getattr(node, 'name', 'module')}")


def _writes(statements: list) -> Counter:
    return Counter(node.id for statement in statements if not isinstance(statement, (ast.FunctionDef, ast.ClassDef))
                   for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))


def _require_function_body(tree: ast.Module, name: str, source: str) -> None:
    node = _function(tree, name)
    if [ast.dump(stmt) for stmt in _body(node)] != [ast.dump(stmt) for stmt in ast.parse(source).body]:
        raise ValueError(f"Unsupported native configuration contract in {name}. Review its loader and key rules.")


def _parameter_values(node: ast.FunctionDef, supplied: dict) -> dict:
    if node.args.posonlyargs or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
        raise ValueError(f"Unsupported native replay signature: {node.name}")
    names = [parameter.arg for parameter in node.args.args]
    required = set(names[:len(names) - len(node.args.defaults)])
    missing, unknown = required - supplied.keys(), supplied.keys() - set(names)
    if missing or unknown:
        raise ValueError(f"Recorded PT arguments for {node.name}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    defaults = {name: ast.literal_eval(value)
                for name, value in zip(names[len(required):], node.args.defaults) if name not in supplied}
    return {**defaults, **supplied}


def _route(tree: ast.Module, entry: ast.FunctionDef) -> bool:
    assignments = '''
if _kv_layout_hcu_fa and v_buffer.ndim == 4:
    kv_head_num = v_buffer.shape[-3]
else:
    kv_head_num = v_buffer.shape[-2]
kv_group_num = q.shape[1] // kv_head_num
'''
    _require_statements(entry, assignments)
    body = _body(entry)
    if (len(body) != 7 or not all(isinstance(node, ast.Assert) for node in body[:3])
            or not isinstance(body[5], ast.If) or not isinstance(body[6], ast.If)):
        raise ValueError("Unsupported decode entry branching before the native configuration lookups")
    lean, select = body[5:]
    if not isinstance(lean.test, ast.BoolOp) or not isinstance(lean.test.op, ast.And) or not any(
        ast.dump(term) == ast.dump(ast.parse("lean_locks is not None", mode="eval").body)
        for term in lean.test.values
    ) or lean.orelse:
        raise ValueError("Cannot establish that the decode replay bypasses the Lean launch")
    grouped = _function(tree, "decode_attention_fwd_grouped")
    if (ast.unparse(select.test) != "kv_group_num == 1" or len(select.orelse) != 1
            or not isinstance(select.orelse[0], ast.Expr)):
        raise ValueError("Unsupported native grouped decode route")
    _bound_call(select.orelse[0].value, grouped.name, [
        "q", "k_buffer", "v_buffer", "o", "kv_indptr", "kv_indices", "attn_logits", "attn_lse",
        "num_kv_splits", "max_kv_splits", "sm_scale * k_scale", "v_scale",
    ], ["logit_cap", "sinks", "xai_temperature_len", "has_mla", "use_pdl", "page_size", "score_mod", "aux_tensors"])

    branch = _body(grouped)
    fused = len(branch) == 5
    if fused:
        guard_call, skip_reduction = ast.parse(FUSION_ROUTE).body
        if (ast.dump(branch[1]) != ast.dump(guard_call) or ast.dump(branch[3]) != ast.dump(skip_reduction)):
            raise ValueError("Unsupported guarded single-split route for the native configuration check")
        _require_function_body(tree, FUSION_GUARD, FUSION_GUARD_BODY)
        guard = _function(tree, FUSION_GUARD)
        expected_arguments = [node.id for node in guard_call.value.args]
        if ([arg.arg for arg in guard.args.args] != expected_arguments or guard.args.posonlyargs
                or guard.args.kwonlyargs or guard.args.vararg or guard.args.kwarg or guard.args.defaults
                or guard.decorator_list):
            raise ValueError("Unsupported guarded single-split signature for the native configuration check")
        stage1, stage2 = branch[2], branch[4]
    elif len(branch) == 3:
        stage1, stage2 = branch[1:]
    else:
        raise ValueError("Unsupported grouped launch chain for the native configuration check")
    if not isinstance(stage1, ast.Expr) or not isinstance(stage2, ast.Expr):
        raise ValueError("Unsupported grouped launch chain for the native configuration check")
    _require_statements(grouped, "tune_mla, forced_kv_splits = _mla_launch_plan(q, k_buffer, max_kv_splits, has_mla)")
    keywords = {name: name for name in (
        "has_mla", "use_pdl", "page_size", "score_mod", "aux_tensors", "tune_mla", "forced_kv_splits",
    )}
    if fused:
        keywords.update(fused_output="o if fuse else None", fused_v_scale="v_scale if fuse else 1.0")
    _bound_call(stage1.value, "_decode_grouped_att_m_fwd", [
        "q", "k_buffer", "v_buffer", "attn_logits", "attn_lse", "kv_indptr", "kv_indices",
        "num_kv_splits", "max_kv_splits", "sm_scale_withk", "logit_cap", "xai_temperature_len",
    ], keywords)
    _bound_call(stage2.value, "_decode_softmax_reducev_fwd", [
        "attn_logits", "attn_lse", "q", "o", "v_scale", "v_buffer", "kv_indptr",
        "num_kv_splits", "max_kv_splits", "sinks",
    ], ["use_pdl", "forced_kv_splits"])
    _require_statements(_function(tree, "_mla_launch_plan"), '''
if not _mla_tuning_applies(has_mla, k_buffer.shape[-1]):
    return False, 0
''')
    _require_function_body(tree, "_mla_tuning_applies", '''
return (_is_hip and has_mla and head_dim == 576 and is_gfx95_supported()
        and envs.SGLANG_MLA_DECODE_TUNE.get())
''')
    return fused


def _bound_call(call, name: str, arguments: list[str], keywords: list[str] | dict[str, str]) -> None:
    expected = keywords if isinstance(keywords, dict) else {key: key for key in keywords}
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != name
            or [ast.unparse(arg) for arg in call.args] != arguments
            or len(call.keywords) != len(expected)
            or {arg.arg: ast.unparse(arg.value) for arg in call.keywords} != expected):
        raise ValueError(f"Unsupported native configuration argument flow into {name}")


def _tensor_shape(arguments: dict, key: str) -> list[int]:
    tensor = arguments.get(key)
    if not isinstance(tensor, dict) or tensor.get("kind") != "tensor":
        raise ValueError(f"Expected a recorded tensor for {key}")
    return tensor["shape"]


def _replay_values(arguments: dict, environment: list[str]) -> dict:
    layout = "true"
    for assignment in environment:
        name, _, value = assignment.partition("=")
        if name == "SGLANG_KV_LAYOUT_HCU_FA":
            layout = value.casefold()
    if layout not in {"true", "1", "false", "0"}:
        raise ValueError("Unrecognized SGLANG_KV_LAYOUT_HCU_FA for the native configuration check")
    q, k, v = (_tensor_shape(arguments, name) for name in ("q", "k_buffer", "v_buffer"))
    if (layout not in {"true", "1"} or len(q) != 3 or len(k) != 4 or len(v) != 4
            or type(arguments["page_size"]) is not int or arguments["page_size"] <= 1
            or k[-2] != v[-1] or k[-2] != arguments["page_size"] or k[-3] != v[-3]
            or q[-1] != k[-1] or k[-3] <= 0 or q[1] % k[-3] or q[1] // k[-3] <= 1
            or arguments["has_mla"] is not False or arguments["lean_locks"] is not None
            or arguments["score_mod"] is not None or arguments["aux_tensors"] is not None):
        raise ValueError("Unsupported replay route. Native config check covers non-MLA HND paged grouped decode without Lean or score modifiers.")
    return {**arguments, "Lk": k[-1], "Lv": v[-2], "kv_group_num": q[1] // k[-3],
            "forced_kv_splits": 0, "aux0": None, "logits": arguments["attn_logits"],
            "att_out": arguments["attn_logits"], "lse": arguments["attn_lse"], "att_lse": arguments["attn_lse"],
            "MAX_KV_SPLITS": arguments["max_kv_splits"], "HAS_SINK": arguments["sinks"] is not None}


def _fused_replay(values: dict, label: str) -> bool:
    q, k, v = (_tensor_shape(values, name) for name in ("q", "k_buffer", "v_buffer"))
    if (label != "gfx938_cu72" or values["max_kv_splits"] != 1 or values["forced_kv_splits"] != 0
            or values["page_size"] != 64 or values["use_pdl"] or values["sinks"] is not None
            or values["kv_group_num"] != 4 or q[-1] != 128 or k[-2:] != [64, 128] or v[-2:] != [128, 64]
            or not all(values[name]["dtype"] == dtype for name, dtype in (
                ("q", "bfloat16"), ("k_buffer", "float8_e4m3fn"), ("v_buffer", "float8_e4m3fn"),
            ))):
        return False
    for name, shape, dtype in (
        ("o", q, "bfloat16"),
        ("attn_logits", [*q[:2], 1, 128], "float32"),
        ("attn_lse", [*q[:2], 1], "float32"),
    ):
        actual = _tensor_shape(values, name)
        stride = values[name]["stride"]
        if (actual != shape or values[name]["dtype"] != dtype or (0 not in shape and any(
                size != 1 and step != expected
                for size, step, expected in zip(shape, stride, contiguous_stride(shape), strict=True)
        ))):
            return False
    # Device placement and storage-alias eligibility are verified on the actual replay.
    return True


def _key_argument(expression: ast.expr, values: dict):
    if isinstance(expression, ast.Name) and expression.id in values:
        value = values[expression.id]
        if isinstance(value, dict) and value.get("kind") == "tensor":
            return f"torch.{value['dtype']}"
        return value
    if isinstance(expression, ast.Constant):
        return expression.value
    if ast.unparse(expression) == "forced_kv_splits > 0":
        return values["forced_kv_splits"] > 0
    raise ValueError(f"Unsupported native configuration key term: {ast.unparse(expression)}")


def _is_config_launch(statement: ast.stmt, kernel: str) -> bool:
    return (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Subscript)
            and ast.unparse(statement.value.func.value) == kernel
            and any(arg.arg is None and ast.unparse(arg.value) == "config" for arg in statement.value.keywords))


def _launcher_key(launcher: ast.FunctionDef, kernel: str, values: dict, *, fused_route: bool = False) -> str:
    _require_statements(launcher, f'kernel_name = {kernel!r}')
    key_calls = [node.value for node in launcher.body if isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "key"]
    statements = [ast.unparse(node) for node in launcher.body]
    lookups = [index for index, line in enumerate(statements) if line == "config = _get_config(kernel_name, key)"]
    launches = [(index, stmt.value) for index, stmt in enumerate(launcher.body) if _is_config_launch(stmt, kernel)]
    specialized = False
    mode_loops = [(index, stmt) for index, stmt in enumerate(launcher.body)
                  if isinstance(stmt, ast.For) and ast.unparse(stmt.target) == "v_specialization"]
    if mode_loops:
        if kernel != GROUPED_KERNEL or not fused_route or launches or len(mode_loops) != 1:
            raise ValueError(f"Unsupported V specialization launch in {launcher.name}")
        index, loop = mode_loops[0]
        setup = ast.parse(V_SPECIALIZATION_SETUP).body
        if (ast.unparse(loop.iter) != "(1, 2) if specialize_v else (0,)" or loop.orelse
                or len(loop.body) != 1 or not _is_config_launch(loop.body[0], kernel)
                or [ast.dump(stmt) for stmt in launcher.body[index - len(setup):index]]
                != [ast.dump(stmt) for stmt in setup]):
            raise ValueError(f"Unexpected V specialization guard or launch order in {launcher.name}")
        _require_statements(launcher, V_SPECIALIZATION_SETUP)
        _require_statements(launcher, "grid = (head_tiles, batch, forced_kv_splits or MAX_KV_SPLITS)")
        launches = [(index, loop.body[0].value)]
        specialized = True
    writes = _writes(launcher.body)
    if len(key_calls) != 1 or len(lookups) != 1 or len(launches) != 1 or writes["key"] != 1:
        raise ValueError(f"Cannot establish native configuration lookup and launch for {kernel}")
    launch_index, launch = launches[0]
    if kernel == GROUPED_KERNEL:
        fused_args = {kw.arg: ast.unparse(kw.value) for kw in launch.keywords if kw.arg in FUSION_KERNEL_ARGUMENTS}
        if fused_args != (FUSION_KERNEL_ARGUMENTS if fused_route else {}):
            raise ValueError(f"Unsupported guarded single-split kernel arguments into {kernel}")
        if specialized:
            v_args = {kw.arg: ast.unparse(kw.value) for kw in launch.keywords if kw.arg in V_SPECIALIZATION_ARGUMENTS}
            if (v_args != V_SPECIALIZATION_ARGUMENTS or ast.unparse(launch.func.slice) != "grid"
                    or writes["v_specialization"] != 1):
                raise ValueError(f"Unexpected V specialization arguments into {kernel}")
        elif any(kw.arg in {"V_Scatter_Flags", "V_SPECIALIZATION"} for kw in launch.keywords):
            raise ValueError(f"Unsupported unguarded V specialization arguments into {kernel}")
        if fused_route:
            defaults = {arg.arg: ast.unparse(value) for arg, value in zip(
                reversed(launcher.args.args), reversed(launcher.args.defaults),
            )}
            if (defaults.get("fused_output") != "None" or defaults.get("fused_v_scale") != "1.0"
                    or writes["fused_output"] or writes["fused_v_scale"]):
                raise ValueError("Unexpected guarded single-split launcher defaults or reassignment")
    lookup = lookups[0]
    guarded = [node for node in launcher.body[lookup + 1:launch_index] if isinstance(node, ast.If)
               and ast.unparse(node.test) == "config is None" and not node.orelse]
    if len(guarded) != 1 or _writes(guarded)["config"] != 1 or writes["config"] != 2:
        raise ValueError(f"Cannot establish that an accepted native configuration reaches {kernel}")
    call = key_calls[0]
    if (not isinstance(call, ast.Call) or ast.unparse(call.func) != "_get_key" or call.keywords
            or len(call.args) != 1 or not isinstance(call.args[0], (ast.List, ast.Tuple))):
        raise ValueError(f"Unsupported native key expression for {kernel}")
    arguments = (_key_argument(expr, values) for expr in call.args[0].elts)
    return str(tuple(argument for argument in arguments if argument is not None))


def _configs(case: Path, directory: Path, inventory: set[str]) -> dict:
    if not workspace._exists(case / directory):
        raise ValueError(f"Missing native configuration directory: {case / directory}")
    root = workspace._directory(case / directory)
    documents = {}
    for path in [*sorted(root.glob("*-device=*.json")), *sorted(root.glob("*/*-device=*.json"))]:
        kernel, device = path.stem.split("-device=", 1)
        if "=" in device:
            continue
        relative = path.relative_to(case).as_posix()
        if relative not in inventory or (kernel, device) in documents:
            raise ValueError(f"Unsealed or duplicate native configuration export: {relative}")
        raw = workspace._regular_file(case, relative).read_bytes()
        document = json.loads(raw)
        if not isinstance(document, dict) or not isinstance(document.get("config"), dict):
            raise ValueError(f"Invalid native configuration export: {relative}")
        documents[kernel, device] = relative, workspace._sha256(raw), document["config"]
    return documents


def check_config_hits(case, *, module: str, device: dict, environment: list[str]) -> list[dict]:
    """Check captured native options against a sealed case without importing its source or Triton."""
    case = Path(case)
    manifest = workspace.load_verified(case)
    if (manifest["entry"] != ENTRY or not isinstance(module, str)
            or not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", module)):
        raise ValueError(f"No build-time native configuration recipe for {module}.{manifest['entry']}")
    arch = device.get("arch") if isinstance(device, dict) else None
    units = device.get("compute_units") if isinstance(device, dict) else None
    if not isinstance(arch, str) or not re.fullmatch(r"gfx[0-9a-f]+", arch) or type(units) is not int or units <= 0:
        raise ValueError("Native configuration check needs the source run's HIP architecture and compute-unit count")
    label = f"{arch}_cu{units}"
    source = Path(*module.split(".")).with_suffix(".py")
    code = {item["path"] for item in manifest["required_files"] if item["role"] == "code"}
    runtime = {item["path"] for item in manifest["required_files"] if item["role"] == "runtime"}
    if source.as_posix() not in code:
        raise ValueError(f"Native fixed module is absent from the source inventory: {source.as_posix()}")
    source_path = workspace._regular_file(case, source.as_posix())
    try:
        tree = ast.parse(source_path.read_bytes(), filename=str(source_path))
    except SyntaxError as error:
        raise ValueError(f"Cannot read native fixed module {source_path}: {error}") from error
    _require_statements(tree, NATIVE_GLOBALS)
    for name, body in NATIVE_FUNCTIONS.items():
        _require_function_body(tree, name, body)
    entry = _function(tree, ENTRY)
    fused_route = _route(tree, entry)
    pt_path = workspace._required_file(case, manifest, manifest["pt_path"])
    try:
        recorded_entry, arguments, _ = read_pt(pt_path, metadata_only=True)
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError, pickle.UnpicklingError) as error:
        raise ValueError(f"Cannot derive native configuration keys from recorded PT {manifest['pt_path']}: {error}") from error
    if recorded_entry != ENTRY:
        raise ValueError(f"PT entry {recorded_entry!r} does not match the fixed replay entry {ENTRY}")
    values = _replay_values(_parameter_values(entry, arguments), environment)
    grouped = _function(tree, "_decode_grouped_att_m_fwd")
    reduction = _function(tree, "_decode_softmax_reducev_fwd")
    _require_statements(grouped, VALUE_HEAD_DIM + '''
Lk = k_buffer.shape[-1]
if _kv_layout_hcu_fa and k_buffer.ndim == 4:
    kv_head_num = k_buffer.shape[-3]
else:
    kv_head_num = k_buffer.shape[-2]
kv_group_num = q.shape[1] // kv_head_num
aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(score_mod, aux_tensors)
''')
    _require_statements(reduction, VALUE_HEAD_DIM + 'MAX_KV_SPLITS = max_kv_splits\nHAS_SINK = sinks is not None')
    snapshots = _configs(case, source.parent / "config", runtime)
    hits = []
    for kernel, launcher, required in ((GROUPED_KERNEL, grouped, REQUIRED | {"BLOCK_N"}),
                                       (REDUCE_KERNEL, reduction, REQUIRED)):
        key = _launcher_key(launcher, kernel, values, fused_route=fused_route)
        if (kernel, label) not in snapshots:
            raise ValueError(f"Missing native configuration for {kernel} on {label}. Observed key: {key}")
        path, digest, entries = snapshots[kernel, label]
        if key not in entries:
            raise ValueError(f"Native configuration key miss for {kernel} on {label} in {path}. Observed key: {key}")
        options = entries[key]
        if (not isinstance(options, dict) or not required <= options.keys() <= required | EXTRA
                or any(type(option) is not int for option in options.values())):
            raise ValueError(f"Native _get_config would reject options in {path} for {key}: {options!r}")
        hits.append({"kernel": kernel, "key": key, "device": label, "path": path, "sha256": digest, "options": options})
    return hits[:1] if fused_route and _fused_replay(values, label) else hits
