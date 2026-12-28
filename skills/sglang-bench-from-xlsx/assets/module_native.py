"""Resolve known module boundaries to the project's own Python classes."""

from importlib import import_module


SPECIAL = {"glm": "dsa", "v4": "dsv4", "hy4": "dsa"}
SPARSE_PAGES = {"dsa": 64, "dsv4": 256}
BACKEND_MODULES = {
    "triton": "triton_backend", "fa3": "flashattention_backend",
    "dsa": "dsa_backend", "dsv4": "deepseek_v4_backend",
}


def resolve_backend(case, requested=None):
    """Resolve before grouping. An explicit request is never silently replaced."""
    required = SPECIAL.get(case.get("family"))
    selected = requested or required or "triton"
    reason = ("explicit argument" if requested else
              "native HYV4 gated MLA with DSA and attention sink" if case.get("family") == "hy4" else
              "native GLM sparse MLA with DSA indexer" if required == "dsa" else
              "native DeepSeek V4 / DSpark SWA and compressed KV" if required else
              "default Triton")
    if selected not in BACKEND_MODULES:
        raise ValueError(f"Unknown attention backend: {selected}")
    problem = ""
    if required and selected != required:
        problem = f"Native layer requires {required}, incompatible with {selected}"
    elif not required and selected in SPECIAL.values():
        problem = f"Native layer does not implement {selected}. Use triton or fa3"
    if problem:
        stem = case.get("script_stem", case.get("stage", "decode") + "_shape")
        problem += f". Run sh {stem}.sh {required or 'triton'}"
    return selected, reason, problem


def preflight(backend, case=None):
    """Import the selected backend only in the isolated device process."""
    try:
        if backend == "dsv4":
            from module_models import deepseek_v4
            deepseek_v4.preflight()
        elif backend == "dsa":
            if case and case.get("family") == "hy4":
                from module_models import hy4
                hy4.preflight(case)
            else:
                from module_models import glm_dsa
                glm_dsa.preflight(case)
        import_module("sglang.srt.layers.attention." + BACKEND_MODULES[backend])
    except (ImportError, OSError, AttributeError) as exc:
        raise NotImplementedError(f"{backend} dependency unavailable: {exc}") from exc


def adapter_for(family):
    # No import name, Python expression or class is taken from a workbook.
    if family in ("qwen", "vision"):
        from module_models import qwen
        return qwen
    if family in ("glm", "hy3", "kimi"):
        from module_models import other
        return other
    if family == "v4":
        from module_models import deepseek_v4
        return deepseek_v4
    if family == "hy4":
        from module_models import hy4
        return hy4
    raise NotImplementedError(f"No native single-device module adapter for {family}")


def bind(case, tree):
    """Attach the verified class location or a precise *per-case* rejection."""
    descriptor = case["native"] = {}
    case["default_backend"], case["default_backend_reason"], _ = resolve_backend(case)
    if case.get("unsupported_reason"):
        return
    try:
        descriptor.update(adapter_for(case["family"]).resolve(case))
        if descriptor.get("reason"):
            case["unsupported_reason"] = descriptor["reason"]
        if tree is None:  # inspection without a checkout
            descriptor["unverified"] = True
            return
        if descriptor.get("module"):
            if descriptor.get("class_name"):
                descriptor["source"] = tree.describe(descriptor["module"], descriptor["class_name"])
            elif descriptor.get("reason"):
                descriptor["source"] = tree.describe_file(descriptor["module"])
        if descriptor.get("parent_module"):
            descriptor["parent_source"] = tree.describe_file(descriptor["parent_module"])
        if case["family"] in SPECIAL:
            module = "sglang.srt.layers.attention." + BACKEND_MODULES[case["default_backend"]]
            descriptor["backend_source"] = tree.describe_file(module)
        if not descriptor.get("reason") and not descriptor.get("source"):
            raise ValueError("unresolved native class")
    except (ValueError, NotImplementedError, KeyError, IndexError) as exc:
        prior = case.get("unsupported_reason", "")
        case["unsupported_reason"] = (prior + " " if prior else "") + f"Native resolution: {exc}"


def rejection(case, backend):
    native = case.get("native") or {}
    backend, _, conflict = resolve_backend(case, backend)
    reason = (case.get("unsupported_reason") or native.get("reason") or conflict
              or native.get("blocked_backends", {}).get(backend))
    if reason:
        return reason
    if backend in SPARSE_PAGES and case.get("page_size") not in (None, SPARSE_PAGES[backend]):
        return f"DAS {backend} requires page size {SPARSE_PAGES[backend]}"
    if not native.get("source", {}).get("sha256"):
        return "Missing native source binding. Regenerate with --sglang-root."
    return None
