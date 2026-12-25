"""Map scoped Triton launches to importable Python host functions.

Observe only while executing an enabled attention entry. Store bindings and
code objects, never live frames, tensors or per-forward locals.
"""
from contextlib import contextmanager, ExitStack
from functools import wraps
import inspect
import sys

from module_launch import LaunchProbe

PUBLIC_HOST_POLICY = "nearest_public"


def _function(obj):
    if not inspect.isfunction(obj):
        return None
    return inspect.unwrap(obj)


def _public_function(obj):
    fn = _function(obj)
    if not inspect.isfunction(fn) or fn.__name__.startswith("_") or "<locals>" in fn.__qualname__:
        return None
    return fn


def public_host_frame(frame, boundary):
    """Find the innermost public module function in this observer's scope.

    Resolve each launch on its live stack. A private helper (notably the
    softmax reduction) can be shared by normal and grouped decode. Use the
    defining function's name, not an import alias or the kernel's name.
    Callers must not retain the returned frame.
    """
    while frame is not None and frame.f_globals is not boundary:
        code, namespace = frame.f_code, frame.f_globals
        name = code.co_name
        if name.isidentifier() and not name.startswith("_"):
            module = sys.modules.get(namespace.get("__name__"))
            if module is not None and vars(module) is namespace:
                fn = _public_function(namespace.get(name))
                if fn is not None and fn.__code__ is code:
                    return frame
        frame = frame.f_back
    return None


class HostCatalog:
    """A worker can reuse discoveries, but has no active hooks between passes."""

    def __init__(self):
        self.bindings = {}
        self.functions = {}
        self.delegates = set()
        self.direct = set()

    def _register(self, module, name, fn, namespaces):
        key = f"{module}:{name}"
        self.functions[key] = fn
        sites = self.bindings.setdefault(key, set())
        sites.add((module, name))
        original = getattr(sys.modules[module], name)
        for namespace in namespaces:
            owner = namespace.get("__name__")
            if not owner or owner not in sys.modules:
                continue
            # Include renamed from-imports, even if the original module's
            # symbol and the consumer were imported at different times.
            for alias, value in list(namespace.items()):
                if value is fn or value is original:
                    sites.add((owner, alias))
        return key

    def seed(self, scopes):
        # Never import an unrelated device backend to perform discovery.
        for spec in scopes.values():
            for host in spec.get("host_candidates", ()):
                name, module = host["function"], host["module"]
                if name.startswith("_") or f"{module}:{name}" in self.functions:
                    continue
                fn = _public_function(getattr(sys.modules.get(module), name, None))
                if fn is not None:
                    self._register(module, name, fn, (vars(sys.modules[m]) for m in
                                   host.get("aliases", ()) if m in sys.modules))

    def locate(self, frame, active=None):
        host = public_host_frame(frame, globals())
        if host is None:
            return None
        module, name = host.f_globals["__name__"], host.f_code.co_name
        key = f"{module}:{name}"
        if key != active:
            callers = []
            caller = host.f_back
            while caller is not None and caller.f_globals is not globals():
                callers.append(caller.f_globals)
                parent = caller.f_globals.get("__name__")
                outer = f"{parent}:{caller.f_code.co_name}"
                # A low-overhead launcher can simply delegate. Avoid
                # serializing its large KV a second time on every round.
                if outer in self.functions and outer != key:
                    self.delegates.add(outer)
                caller = caller.f_back
            self._register(module, name, _function(host.f_globals[name]), callers)
        self.direct.add(key)
        return key

    @contextmanager
    def pass_through(self, scopes, capture=None):
        self.seed(scopes)
        trace = HostTrace(self, scopes, capture)
        with ExitStack() as stack:
            if capture is not None:
                for key, sites in self.bindings.items():
                    for module, name in sites:
                        if f"{module}:{name}" in scopes:
                            continue  # root dispatch is already intercepted
                        owner = sys.modules.get(module)
                        original = getattr(owner, name, None)
                        if _function(original) is not self.functions[key]:
                            continue
                        setattr(owner, name, trace.proxy(key, original))
                        stack.callback(setattr, owner, name, original)
            trace.probe = stack.enter_context(LaunchProbe(trace.on_launch))
            yield trace


class Invocation:
    def __init__(self, key, scope):
        self.key, self.scope = key, scope
        self.kernels = []
        self.delegated = False
        self.problems = []

    def evidence(self, limitations):
        problems = self.problems + list(limitations)
        if not self.kernels:
            problems.append("No observable Triton launch in this host invocation")
        return dict(host_function=self.key.split(":")[-1], launch_scope=self.scope,
                    host_policy=PUBLIC_HOST_POLICY,
                    kernels=self.kernels, kernels_verified=not problems,
                    kernel_verification_reason="; ".join(dict.fromkeys(problems)))


class HostTrace:
    def __init__(self, catalog, scopes, capture):
        self.catalog, self.scopes, self.capture = catalog, scopes, capture
        self.roots = []
        self.stack = []
        self.missed = set()
        self.unresolved = set()
        self.probe = None

    def on_launch(self, frame, name):
        if not self.roots:
            return
        key = self.catalog.locate(frame, self.stack[-1].key if self.stack else None)
        if self.capture is None:
            return
        if not key:
            location = f"{frame.f_code.co_filename}:{frame.f_lineno}"
            if self.stack:
                self.stack[-1].problems.append(f"Unresolved launch at {location}")
            else:
                self.unresolved.add(location)
        elif self.stack and self.stack[-1].key == key:
            self.stack[-1].kernels.append(name)
        else:
            if self.stack:
                self.stack[-1].delegated = True
            self.missed.add(key)

    def proxy(self, key, fn):
        @wraps(fn)
        def launch_host(*args, **kwargs):
            if not self.roots:
                return fn(*args, **kwargs)
            return self.invoke(key, fn, args, kwargs)
        return launch_host

    def enter(self, root, fn, args, kwargs):
        self.roots.append(root)
        try:
            # A normal GQA entry may be its own direct host. Do not assume
            # this for a scope that only dispatches to deeper implementations.
            if self.capture is not None:
                # A consumer may have imported the root under a local alias.
                source = _public_function(fn)
                if source is not None:
                    key = f"{source.__module__}:{source.__name__}"
                    if self.catalog.functions.get(key) is source:
                        return self.invoke(key, fn, args, kwargs)
            return fn(*args, **kwargs)
        finally:
            self.roots.pop()

    def invoke(self, key, fn, args, kwargs):
        if self.stack:
            self.stack[-1].delegated = True
        event = Invocation(key, self.roots[-1])
        self.stack.append(event)
        try:
            out = self.capture(event, fn, args, kwargs)
            if event.delegated and not event.kernels:
                self.catalog.delegates.add(key)
            return out
        finally:
            self.stack.pop()
