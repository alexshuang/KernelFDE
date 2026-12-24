"""Observe Python Triton launches in a serial worker during discovery, profile or dump.

The original launcher still handles tuning, specialization and execution. One
outer call counts once, even if a tuner tries several configs or a JIT subclass
calls super().run(). The callback receives a live frame and should not retain it.
"""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
import os
import sys
from types import CodeType


# A saved kernel[grid] callable can outlive one probe and be called in another.
# Do not close over the worker, its inputs, or a particular probe in a wrapper.
_active = ContextVar("triton_launch_probe", default=None)


def _kernel_types(triton):
    """Find actual method owners, including overrides loaded by the HCU wheel."""
    runtime = getattr(triton, "runtime", None)
    modules = (triton, runtime, sys.modules.get("triton.runtime.jit"),
               sys.modules.get("triton.runtime.autotuner"),
               sys.modules.get("triton.utils.hcutuner"))
    pending = []
    for module in modules:
        for name in ("KernelInterface", "KernelWithConfigInterface", "JITFunction",
                     "Autotuner", "Heuristics"):
            cls = getattr(module, name, None)
            if isinstance(cls, type) and cls is not object:
                pending.append(cls)
    seen = set()
    while pending:
        cls = pending.pop()
        if cls not in seen:
            seen.add(cls)
            pending.extend(cls.__subclasses__())
            yield cls


def _kernel_name(kernel):
    """Unwrap only for identification. Always execute the decorated object."""
    name = None
    seen = set()
    while kernel is not None and id(kernel) not in seen:
        seen.add(id(kernel))
        if (os.getenv("TRITON_HCUTUNE_COMPILE_ONLY") == "1"
                and any(c.__name__ == "Hcutuner" for c in type(kernel).__mro__)
                and not getattr(kernel, "perf_mode", False)):
            return None
        label = getattr(kernel, "__name__", None) or getattr(kernel, "_fn_name", None)
        if isinstance(label, str) and label:
            name = label
        wrapped = getattr(kernel, "fn", None)
        kernel = wrapped if wrapped is not None else getattr(kernel, "base_fn", None)
    return name or ""


def _invoke(kernel, launch, args, kwargs):
    probe = _active.get()
    if probe is None or probe._dispatching:
        return launch(*args, **kwargs)
    probe._dispatching = True
    try:
        if kwargs.get("warmup", False):
            return launch(*args, **kwargs)
        name = _kernel_name(kernel)
        if name is None:  # Hcutuner can return normally after compile-only.
            return launch(*args, **kwargs)
        # Skip this function and our wrapper. A launcher saved before this
        # context can still reach the run probe via Triton's original lambda.
        frame = sys._getframe(2)
        while frame and (frame.f_code in probe._runtime_codes
                         or frame.f_globals.get("__name__", "").startswith("triton.")):
            frame = frame.f_back
        if not frame or not name:
            probe._limit("Could not resolve Triton launch name or host frame")
            return launch(*args, **kwargs)
        if probe.launch_scope is not None:
            # The profiler needs the CPU interval of the actual enqueue. The
            # normal discovery/dump observers report only successful calls.
            with probe.launch_scope(frame, name):
                return launch(*args, **kwargs)
        result = launch(*args, **kwargs)
        probe.on_launch(frame, name)
        return result
    finally:
        probe._dispatching = False


def _observe_getitem(original):
    @wraps(original)
    def getitem(kernel, grid):
        launch = original(kernel, grid)

        @wraps(launch)
        def execute(*args, **kwargs):
            return _invoke(kernel, launch, args, kwargs)

        return execute
    return getitem


def _observe_run(original):
    @wraps(original)
    def run(kernel, /, *args, **kwargs):
        return _invoke(kernel, original, (kernel, *args), kwargs)
    return run


class LaunchProbe:
    """Temporarily observe logical launches. No Triton dependency at import time."""

    def __init__(self, on_launch, *, launch_scope=None):
        self.on_launch = on_launch
        self.launch_scope = launch_scope
        self.limitations = []
        self.native_launches = 0
        self.untracked_launches = 0
        self.native_hook_available = False
        self._runtime_codes = set()
        self._dispatching = False
        self._stack = None

    def _limit(self, reason):
        if reason not in self.limitations:
            self.limitations.append(reason)

    def _attach(self, cls, attr, decorate):
        # Python special methods are resolved on the type. Only replace
        # definitions, never create attributes on inheriting classes.
        original = vars(cls).get(attr)
        if original is None:
            return
        code = getattr(original, "__code__", None)
        if code is not None:
            self._runtime_codes.add(code)
            self._runtime_codes.update(c for c in code.co_consts if isinstance(c, CodeType))
        try:
            setattr(cls, attr, decorate(original))
        except (AttributeError, TypeError) as exc:
            self._limit(f"Cannot observe {cls.__qualname__}.{attr}: {exc}")
            return
        self._stack.callback(setattr, cls, attr, original)

    def _native_enter(self, *args, **kwargs):
        # Physical entries may include tuning trials. Never use their count
        # or compiled names as the sequence of logical Python calls.
        if _active.get() is self:
            self.native_launches += 1
            if not self._dispatching:
                self.untracked_launches += 1

    def _native_hook(self, triton):
        runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
        if not hasattr(runtime, "launch_enter_hook"):
            runtime = getattr(getattr(triton, "compiler", None), "CompiledKernel", None)
        if not hasattr(runtime, "launch_enter_hook"):
            return
        chain = runtime.launch_enter_hook
        hook = self._native_enter
        if hasattr(chain, "add") and hasattr(chain, "remove"):
            # Use the same bound method for add and remove. Some versions
            # compare identity, and an add can fail after modifying the chain.
            def detach():
                try:
                    chain.remove(hook)
                except Exception as exc:
                    self._limit(f"Cannot unregister Triton launch hook: {exc}")
            self._stack.callback(detach)
            chain.add(hook)
        elif chain is None:
            # Older releases have a single slot. Leave any existing hook alone.
            runtime.launch_enter_hook = hook
            self._stack.callback(setattr, runtime, "launch_enter_hook", None)
        else:
            return
        self.native_hook_available = True

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("LaunchProbe already active")
        self.limitations.clear()
        self.native_launches = 0
        self.untracked_launches = 0
        self.native_hook_available = False
        self._runtime_codes.clear()
        self._stack = ExitStack()
        try:
            try:
                triton = import_module("triton")
            except Exception as exc:
                self._limit(f"Triton launch tracking unavailable: {exc}")
                return self
            classes = list(_kernel_types(triton))
            if not classes:
                self._limit("No Triton Python kernel interface found")
            for cls in classes:
                self._attach(cls, "__getitem__", _observe_getitem)
                self._attach(cls, "run", _observe_run)
            if self.launch_scope is None:
                try:
                    self._native_hook(triton)
                except Exception as exc:
                    # Native hooks are supplemental. Avoid interfering with
                    # profiler-owned hooks on the independent profile pass.
                    self._limit(f"Cannot register Triton launch hook: {exc}")
            token = _active.set(self)
            self._stack.callback(_active.reset, token)
            return self
        except BaseException:
            self._stack.close()
            self._stack = None
            raise

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        stack.close()
