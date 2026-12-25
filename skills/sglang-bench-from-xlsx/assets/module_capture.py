"""Capture selected calls in measured module forwards, never in warmup/profile.

Only the device worker imports TritonX, Torch or SGLang. The worker is serial:
TRITON_DUMP_DIR is a process-wide TritonX setting.
"""

from contextlib import contextmanager, nullcontext
from functools import wraps
from importlib import import_module
import inspect
import json
import os
from pathlib import Path

from module_hosts import HostCatalog

from module_replay import (
    describe, digest, file_digest, layout_path, metadata, pack_scheduler, sample_difference, target_callable,
    transform_scheduler, validate_indices, var_keyword_name,
)


def attention_targets(backend, phase, family=None, case=None):
    """Native attention lookup sites, including imports bound by the FA3 consumer."""
    candidates = []

    def add(module, *symbols):
        for symbol in symbols:
            candidates.append({
                "module": module,
                "function": symbol,
                "sampling": "all" if phase == "prefill" else "power_of_2",
                "optional": True,
                "trace_launches": backend == "triton" or symbol.startswith("triton_"),
            })

    if backend == "dsa":
        if family == "hy4":
            from module_models import hy4
            return hy4.attention_targets(phase, case)
        from module_models import glm_dsa
        return glm_dsa.attention_targets(phase, case)
    if backend == "dsv4":
        from module_models import deepseek_v4
        return deepseek_v4.attention_targets(phase)
    if family == "vision":
        add("sglang.srt.layers.attention.vision",
            "context_attention_fwd" if backend == "triton" else "flash_attn_func")
    elif backend == "triton":
        # TritonAttnBackend.__init__ binds these symbols once to the instance.
        base = "sglang.kernels.ops.attention."
        if phase in ("decode", "draft_decode"):
            add(base + "decode_attention", "decode_attention_fwd")
        else:
            if phase in ("target_verify", "dspark"):
                add(base + "verify_mla", "verify_shared_kv_fwd")
                add(base + "verify_splitkv", "verify_splitkv_fwd")
            add(base + "extend_attention", "extend_attention_fwd", "extend_attention_fwd_unified")
            if os.environ.get("SGLANG_USE_TRITON_EXTEND_FROM_AITER") == "1":
                add("aiter.ops.triton.extend_attention", "extend_attention_fwd")
    elif backend == "fa3":
        base = "sglang.srt.layers.attention."
        functions = ("flash_attn_with_kvcache", "vllm_flash_attn_with_kvcache",
                     "flash_attn_varlen_func", "vllm_flash_attn_varlen_func")
        add(base + "flashattention_backend", *functions, "varlen_fwd_unified")
        # On HCU the high-level FA3 wrapper can dispatch back to Triton.
        # Prefer the actual leaf if it is a Python function with a signature.
        add(base + "flashattention_interface", *(f + "_interface" for f in functions),
            "varlen_fwd_unified_interface", "triton_vllm_flash_attn_varlen_func",
            "triton_vllm_flash_attn_with_kvcache")
        add(base + "hcu_native_swa", "native_hcu_sliding_attention")
    else:
        raise ValueError(f"Unknown attention backend: {backend}")
    return candidates


def _load_dumper():
    triton = import_module("triton")
    original_jit = triton.jit
    try:
        return import_module("tritonx").dump_inputs
    finally:
        # Imported TritonX 1fb7d52 replaces triton.jit as a side effect.
        triton.jit = original_jit


def _dump_options(layout):
    # Preserve integer masks for standalone-triton-op's restricted reader.
    if any(t["dtype"] in ("bool", "uint8") for t in layout["tensors"].values()):
        return {"compress_all": False}
    return {}


def _bypass(fn):
    if getattr(fn, "__decorator_name__", None) != "dump_inputs":
        return fn

    @wraps(fn)
    def quiet(*args, **kwargs):
        return fn(*args, **dict(kwargs, dump=False))

    return quiet


@contextmanager
def _dump_dir(directory):
    original = os.environ.get("TRITON_DUMP_DIR")
    os.environ["TRITON_DUMP_DIR"] = str(directory)
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("TRITON_DUMP_DIR", None)
        else:
            os.environ["TRITON_DUMP_DIR"] = original


def _native_path(directory, fn, arguments):
    # Only locate the file. TritonX itself must decide whether to write it.
    replay = import_module("tritonx.replay")
    name = replay.get_func_name(fn)
    signature = replay._compute_inputs_sha256(dict(arguments))
    return directory / "inputs" / f"{name}-{signature}.pt"


@contextmanager
def _stage_lock(directory):
    """Serialize a capture forward with other Linux workers sharing this stage.

    TritonX scans a directory once when initializing its process-local cache.
    Keep the scan, any write and its layout together. Nested hosts share the lock.
    """
    directory.mkdir(parents=True, exist_ok=True)
    if os.name != "posix":
        yield
        return
    import fcntl
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class Capture:
    def __init__(self, targets, root, stage):
        if stage not in ("prefill", "decode"):
            raise ValueError(f"Invalid capture stage {stage!r}")
        self.root = Path(root).expanduser().resolve()
        self.stage = stage
        self.targets = targets
        self.records = []
        self.hits = []
        self.unavailable = {}
        self._installed = {}
        self._current = None
        self.directory = self.root / stage
        self._catalog = HostCatalog()
        self._trace = None
        self._seen_hosts = set()
        self.missed = set()

    def install(self):
        if not self.targets or self._installed:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._dump_inputs = _load_dumper()
        try:
            # If an explicit target also appears in the auto-discovery list,
            # it is mandatory and keeps its own sampling policy.
            for target in sorted(self.targets, key=lambda t: t.get("optional", False)):
                module, symbol = target["module"], target["function"]
                key = f"{module}:{symbol}"
                if key in self._installed:
                    continue
                if target.get("sampling", "all") not in ("power_of_2", "all"):
                    raise ValueError(f"Unsupported sampling for {key}")
                try:
                    owner = import_module(module)
                    if target.get("owner"):
                        owner = getattr(owner, target["owner"])
                    original = getattr(owner, symbol)
                    proxy = target_callable(owner, symbol, target.get("owner"))
                    signature = inspect.signature(proxy)
                except (ImportError, OSError, AttributeError, TypeError, ValueError) as exc:
                    if not target.get("optional"):
                        raise RuntimeError(f"Could not resolve {key}: {exc}") from exc
                    self.unavailable[key] = str(exc)
                    continue
                self._installed[key] = owner, symbol, original
                setattr(owner, symbol, self._hook(key, signature, _bypass(proxy)))
            if not self._installed:
                raise RuntimeError(f"No available capture targets: {self.unavailable}")
        except BaseException:
            self.close()
            raise

    def close(self):
        self._current = None
        while self._installed:
            _, (owner, name, original) = self._installed.popitem()
            setattr(owner, name, original)

    def _targets(self, case):
        # An explicit request for the scope itself overrides auto-discovery.
        targets = case.get("targets_to_capture", self.targets)
        return {f"{t['module']}:{t['function']}": t
                for t in sorted(targets, key=lambda t: not t.get("optional"))}

    def check_launchers(self, case):
        """Probe temporary method binding only. A check never executes the model."""
        scopes = {k: t for k, t in self._targets(case).items()
                  if t.get("trace_launches") and k in self._installed}
        if not scopes:
            return None
        with self._catalog.pass_through(scopes) as trace:
            candidates = sorted(self._catalog.functions)
        return {"scopes": sorted(scopes), "available_host_candidates": candidates,
                "native_hook_available": trace.probe.native_hook_available,
                "limitations": trace.probe.limitations, "executed": False}

    @contextmanager
    def discover(self, case):
        scopes = {k: t for k, t in self._targets(case).items() if t.get("trace_launches")}
        if not scopes:
            yield
            return
        with self._catalog.pass_through(scopes) as trace:
            self._trace = trace
            try:
                yield
            finally:
                self._trace = None

    @contextmanager
    def measure(self, case, step, *, only=None):
        if self._current is not None:
            raise RuntimeError("Cannot nest measured forwards")
        call = {
            "case_id": case["id"], "phase": case["phase"], "module": case["module"],
            "row": case.get("row"), "round": step["round"], "substep": step["substep"],
        }
        for field in ("source", "rank", "derived", "source_stage", "attention_row",
                      "backend", "requested_backend", "backend_reason"):
            if field in case:
                call[field] = case[field]
        if case.get("format") == "sizes":
            for field in ("variant", "logical_layer", "input_len", "batch", "q_tokens",
                          "shape_cell", "dtype_cell", "index_strategy", "history_len"):
                if field in case:
                    call[field] = case[field]
        if "native" in case:
            call["native_class"] = case["native"]["class_name"]
            call["native_sha256"] = case.get("runtime_native_sha256", case["native"]["source"]["sha256"])
        # Grouped draft_decode and draft_extend share a runner. Only enable
        # the entry points requested for this case, even if more are installed.
        active = self._targets(case)
        scopes = {k: t for k, t in active.items() if t.get("trace_launches")}
        self._current = call, active if only is None else scopes
        self.missed = set()
        self._only, self._staged, self._pending = only, [], {}
        try:
            with _stage_lock(self.directory):
                try:
                    probe = self._catalog.pass_through(scopes, self._host) if scopes else nullcontext()
                    with probe as trace:
                        self._trace = trace
                        yield  # Includes the worker's device synchronization.
                    self._trace = None
                    if scopes:
                        self.missed = trace.missed
                        if trace.unresolved:
                            raise RuntimeError(f"No replayable host binding for {sorted(trace.unresolved)}")
                        if only is not None:
                            missing = only - {e.key for e, *_ in self._staged if e}
                            if missing or self.missed:
                                raise RuntimeError(f"Unstable launch path on retry: {sorted(missing | self.missed)}")
                    for event, info, path, layout, problems in self._staged:
                        if event:
                            info.update(event.evidence(problems + trace.probe.limitations))
                        self.records.append(self._commit(info, path, layout, new=path in self._pending))
                        self._pending.pop(path, None)
                        if event:
                            self._seen_hosts.add((call["case_id"], event.key))
                finally:
                    # dump_inputs writes before invoking the host. Roll back only
                    # files created by this pass for rejected or failed calls.
                    for path in list(self._pending):
                        self._rollback(path)
        finally:
            self._trace = self._pending = self._staged = self._only = None
            self._current = None

    def _rollback(self, path):
        stamp = self._pending.pop(path)
        if path.is_file() and path.stat() == stamp:
            path.unlink()

    def _reject(self, path):
        # A later call in this same forward can have the same native hash
        # with different indices. Never let it inherit rejected inputs.
        if path in self._pending and not any(p == path for _, _, p, *_ in self._staged):
            self._rollback(path)

    def _dump(self, fn, args, kwargs, arguments, layout):
        path = _native_path(self.directory, fn, arguments)
        existed = path.exists()
        try:
            with _dump_dir(self.directory):
                # Rebind to see native cache entries produced by earlier calls,
                # other groups or previous runs. Keep overwrite=False.
                result = self._dump_inputs(fn, **_dump_options(layout))(*args, **kwargs)
        finally:
            if not existed and path.is_file():
                self._pending[path] = path.stat()
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"No nonempty TritonX sample for {fn.__name__}: {path}")
        return result, path

    def _host(self, event, fn, args, kwargs):
        """Capture inputs before the host mutates them. Decide ownership after its return."""
        call, active = self._current
        step = call["round"] + 1
        first = ((call["case_id"], event.key) not in self._seen_hosts
                 and not any(e and e.key == event.key for e, *_ in self._staged))
        explicit = active.get(event.key)
        if explicit and (explicit.get("trace_launches") or explicit.get("optional")):
            explicit = None
        periodic = (explicit or active[event.scope]).get("sampling") == "power_of_2"
        due = not periodic or step & (step - 1) == 0
        if self._only is not None and event.key not in self._only:
            return fn(*args, **kwargs)
        if (not explicit and event.key in self._catalog.delegates
                and event.key not in self._catalog.direct):
            result = fn(*args, **kwargs)
            if event.kernels:  # Previously forwarded, now launches directly.
                self._trace.missed.add(event.key)
            return result
        code = self._catalog.functions[event.key].__code__
        info = dict(call, target=event.key, host_source=dict(file=code.co_filename, line=code.co_firstlineno),
                    decode_step=step if self.stage == "decode" else None,
                    sampling_reason=("all" if not periodic else "power_of_2" if due else "first_hit"))
        if not due and (not first or explicit):
            result = fn(*args, **kwargs)
            if result is not False and (event.kernels or not event.delegated):
                self.hits.append(dict(info, sampling_reason="skipped", kernels=event.kernels))
            return result
        fn = _bypass(fn)
        signature = inspect.signature(fn)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        var_keyword = var_keyword_name(signature)
        if var_keyword:
            info["var_keyword"] = var_keyword
        name = event.key.split(":")[-1]
        if (name.startswith("fused_gather_attn_decode_dsv4")
                or name in ("triton_sparse_mla_fwd", "triton_sparse_mla_decode_splitk")):
            validate_indices(bound.arguments, var_keyword, name)
        layout = describe(bound.arguments)
        probe = self._trace.probe
        unknown = probe.untracked_launches
        result, source = self._dump(fn, args, kwargs, bound.arguments, layout)
        if result is False or (event.delegated and not event.kernels):
            self._reject(source)
            return result
        problems = []
        if probe.untracked_launches != unknown:
            problems.append("Native launches outside the observed Python dispatch")
        self.hits.append(dict(info, kernels=event.kernels))
        self._staged.append((event, info, source, layout, problems))
        return result

    def _hook(self, key, signature, fn):
        var_keyword = var_keyword_name(signature)

        @wraps(fn)
        def hook(*args, **kwargs):
            if self._trace is not None and self._trace.stack and self._trace.stack[-1].key == key:
                # An explicitly requested leaf may also be auto-discovered.
                return fn(*args, **kwargs)
            if self._trace is not None and key in self._trace.scopes:
                return self._trace.enter(key, fn, args, kwargs)
            if self._current is None or key not in self._current[1]:
                return fn(*args, **kwargs)
            call = dict(self._current[0], target=key)
            selection = self._current[1][key]
            if selection.get("owner"):
                call["owner"] = selection["owner"]
            # A formal round may include two draft substeps or many layers.
            # Never let the decorator's per-call counter sample a second time.
            n = call["round"] + 1
            if selection.get("sampling") == "power_of_2" and n & (n - 1):
                result = fn(*args, **kwargs)
                if result is not False:
                    self.hits.append(call)
                return result

            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if var_keyword:
                call["var_keyword"] = var_keyword
            # The native caller retains its mutable scheduler. TritonX sees
            # the tensor state before this call, without pickling custom objects.
            dump_fn, dump_args, dump_kwargs = fn, args, kwargs
            if transform_scheduler(bound.arguments, var_keyword, pack_scheduler):
                dump_args, dump_kwargs = bound.args, bound.kwargs

                @wraps(fn)
                def dump_fn(*_args, **_kwargs):
                    return fn(*args, **kwargs)
            tensors = describe(bound.arguments)
            before = len(self._staged)
            result, path = self._dump(dump_fn, dump_args, dump_kwargs, bound.arguments, tensors)
            # Optional outer interfaces may forward to a more precise inner target.
            if result is False or (selection.get("optional") and len(self._staged) != before):
                self._reject(path)
                return result
            self.hits.append(call)
            self._staged.append((None, call, path, tensors, []))
            return result

        return hook

    def _commit(self, call, path, layout, *, new):
        """Bind this call to a native file, preserving the first writer's evidence."""
        sidecar = layout_path(path)
        record = dict(call, path=str(path), layout=str(sidecar), new=new, **layout)
        if new and not sidecar.exists():
            saved = dict(call, format=1, file=path.name, pt_sha256=file_digest(path), **layout)
            sidecar.parent.mkdir(exist_ok=True)
            with sidecar.open("x", encoding="utf-8") as out:
                json.dump(dict(saved, layout_sha256=digest(saved)), out, ensure_ascii=False, indent=2)
            print(f"Captured TritonX input dump {path}", flush=True)
        else:
            try:
                saved = metadata(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                # A native dump may predate this wrapper or have no usable
                # layout. Do not invent its stride/alias information from today.
                record.update(pt_sha256=file_digest(path), layout_sha256=None,
                              sample_case_id=None, replay_match=False, replay_reason=str(exc))
                return record
        reason = sample_difference(saved, record)
        record.update(pt_sha256=saved["pt_sha256"], layout_sha256=digest(saved),
                      sample_case_id=saved["case_id"], replay_match=not reason, replay_reason=reason)
        return record
