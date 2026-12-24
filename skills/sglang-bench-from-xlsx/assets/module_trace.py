"""Short-lived launch labels and conservative Kineto device-event matching."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import inspect
import math
import re
import sys

from module_launch import LaunchProbe


def _host_name(frame, fallback):
    # DAS dual-scope uses an inner closure. Find the enclosing Python launcher
    # rather than labelling that closure or the tuner as the host.
    while frame and frame.f_globals is not globals():
        code = frame.f_code
        fn = frame.f_globals.get(code.co_name)
        if inspect.isfunction(fn) and getattr(inspect.unwrap(fn), "__code__", None) is code:
            return code.co_name
        frame = frame.f_back
    return fallback


class Markers:
    """One registry per trace. Labels only affect the independent profile pass."""

    def __init__(self, record_function):
        self.record = record_function
        self.entries = {}
        self.stack = []
        self.problems = set()

    @contextmanager
    def _mark(self, host, implementation, logical=""):
        label = f"attention/{len(self.entries)}/{host}"
        if logical:
            label += "/" + logical
        self.entries[label] = dict(host_function=host, implementation=implementation,
                                   logical_kernel=logical, parent=self.stack[-1] if self.stack else None)
        self.stack.append(label)
        try:
            with self.record(label):
                yield
        finally:
            self.stack.pop()

    def launch(self, frame, name):
        if not self.stack:
            return nullcontext()
        fallback = self.entries[self.stack[-1]]["host_function"]
        return self._mark(_host_name(frame, fallback), "triton", name)

    def _wrap(self, fn, host, implementation):
        @wraps(fn)
        def marked(*args, **kwargs):
            with self._mark(host, implementation):
                return fn(*args, **kwargs)
        return marked

    @contextmanager
    def install(self, session, case):
        # Look up in loaded modules only. No optional backend or TritonX
        # imports are required to profile a non-Triton installation.
        backend = getattr(getattr(session, "runner", None), "attn_backend", None)
        targets = case.get("profile_targets", case.get("targets_to_capture", ()))
        patched = set()
        with ExitStack() as stack:
            for target in targets:
                name, module = target["function"], target["module"]
                owner = sys.modules.get(module)
                if target.get("owner"):
                    owner = getattr(owner, target["owner"], None)
                implementation = ("triton" if target.get("trace_launches") else
                                  "flashmla" if "mla" in (module + name).lower() else
                                  "fa3" if case.get("backend") == "fa3" else "unknown")
                # TritonAttnBackend stores torch.compiler.disable(fn) in its
                # constructor. Wrap that exact callable, preserving decorators.
                sites = [owner]
                if module.startswith(("sglang.kernels.ops.attention.", "aiter.ops.triton.")):
                    sites.append(backend)
                for site in sites:
                    key = (id(site), name)
                    if site is None or key in patched:
                        continue
                    original = vars(site).get(name) if hasattr(site, "__dict__") else None
                    if not callable(original):
                        continue
                    try:
                        setattr(site, name, self._wrap(original, name, implementation))
                    except (AttributeError, TypeError) as exc:
                        self.problems.add(f"Cannot mark {module}:{name}: {exc}")
                        continue
                    stack.callback(setattr, site, name, original)
                    patched.add(key)
            if targets:
                probe = stack.enter_context(LaunchProbe(None, launch_scope=self.launch))
            yield
            if targets and any(x["implementation"] == "triton" for x in self.entries.values()):
                self.problems.update(probe.limitations)


_DEVICE = {"kernel", "gpu_kernel", "hip_kernel", "cuda_kernel"}
_RUNTIME = {"cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver"}

# An API entry may also enqueue format conversions, fills and allocation
# helpers. These families additionally require a unique matching enqueue.
_NATIVE = {
    "fa3": re.compile(r"\b(?:flash_fwd(?:_splitkv)?_kernel|fmha_fwd(?:_kernel)?|"
                      r"flash_attn_fwd(?:_kernel)?|flash::FlashAttnFwd\w*)\b", re.I),
    "flashmla": re.compile(r"\b(?:flash_mla_(?:decode|sparse|prefill|fwd)(?:_kernel)?|"
                           r"flash_mla::(?:decode|sparse|prefill|fwd)_kernel|"
                           r"(?:sparse|dense)_flash_fwd_kernel)\b", re.I),
}


def _symbol_matches(marker, name):
    logical = marker["logical_kernel"]
    if logical:
        # Exclude companion runtime kernels and autotuning helpers, keeping
        # suffixes from Triton specialisation and compiled C++ template names.
        return bool(re.search(r"(?<!\w)" + re.escape(logical) + r"(?=$|__|[^\w])", name))
    pattern = _NATIVE.get(marker["implementation"])
    return bool(pattern and pattern.search(name))


def _correlation(event):
    args = event.get("args", {})
    value = args.get("correlation", args.get("correlation_id"))
    return str(value) if value not in (None, "", 0, "0", -1, "-1") else None


def _thread(event):
    return event.get("pid"), event.get("tid")


def _intervals(events):
    scopes, launches, counts = defaultdict(list), defaultdict(list), Counter()
    for e in events:
        cat = e.get("cat", "").lower()
        if cat in ("user_annotation", "cpu_op"):
            if e.get("name", "").startswith(("sglang/", "attention/")) and "dur" in e:
                scopes[_thread(e)].append(e)
        elif cat in _RUNTIME:
            cid = _correlation(e)
            if cid and (not e.get("name") or "launch" in e["name"].lower()):
                launches[cid].append(e)
        elif cat in _DEVICE:
            counts[_correlation(e)] += 1
    return scopes, launches, counts


def correlate(events, markers=None):
    """Return all timed device events plus the independently confirmed targets."""
    entries = markers.entries if markers else {}
    problems = set(markers.problems) if markers else set()
    scopes, launches, counts = _intervals(events)
    all_events, targets = [], defaultdict(list)
    # Only a leaf can own an event. A high-level FA3 scope can dispatch to
    # an inner Triton implementation, bypassing native FA3 kernels entirely.
    leaves = set(entries) - {entry["parent"] for entry in entries.values()}
    for i, event in enumerate(events):
        if event.get("cat", "").lower() not in _DEVICE:
            continue
        duration = float(event.get("dur", 0))
        name = event.get("name")
        if not math.isfinite(duration) or duration <= 0 or not name:
            continue
        args = event.get("args", {})
        cid = _correlation(event)
        row = dict(kernel=name, device=args.get("device", event.get("pid", "")),
                   stream=args.get("stream", event.get("tid", "")), start_us=event["ts"],
                   duration_us=duration, correlation=cid, scope="unattributed")
        all_events.append(row)
        if len(launches.get(cid, ())) != 1 or counts[cid] != 1:
            continue
        launch = launches[cid][0]
        thread = _thread(launch)
        matching = [s for s in scopes.get(thread, ())
                    if s["ts"] <= launch["ts"] < s["ts"] + s["dur"]]
        labels = [s["name"] for s in sorted(matching, key=lambda s: -s["dur"])]
        row["scope"] = " > ".join(labels) or "unattributed"
        selected = leaves.intersection(labels)
        if len(selected) != 1 or None in thread:
            continue
        label = next(iter(selected))
        marker = entries[label]
        if _symbol_matches(marker, name):
            targets[label].append(dict(row, row_kind="target_kernel", event_id=i,
                                       host_function=marker["host_function"],
                                       logical_kernel=marker["logical_kernel"],
                                       implementation=marker["implementation"]))
    if not leaves:
        problems.add("No instrumented target executed in this profile")
    confirmed = []
    for label in sorted(leaves):
        candidates = targets[label]
        if not candidates:
            problems.add(f"No uniquely correlated target for {entries[label]['host_function']}")
        elif entries[label]["logical_kernel"] and len(candidates) != 1:
            # One logical launch can run many trials on a cold tuner cache.
            problems.add(f"Multiple launches for {entries[label]['logical_kernel']} (possible tuning)")
        else:
            confirmed.extend(candidates)
    status = "UNVERIFIED" if not confirmed else "PARTIAL" if problems else "VERIFIED"
    return all_events, sorted(confirmed, key=lambda r: r["start_us"]), status, "; ".join(sorted(problems))
