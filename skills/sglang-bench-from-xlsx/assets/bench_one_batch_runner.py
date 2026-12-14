"""Install local hooks and invoke the installed SGLang one-batch CLI."""

from contextlib import ExitStack
from importlib import import_module
import inspect
import json
import os
from runpy import run_module
import sys

from capture_decode import CaptureError, install_capture
from chunked_prefill import ChunkedPrefillError, install_chunked_prefill


class RunnerError(Exception):
    pass


def token_setting(name):
    value = os.environ.get(name, "")
    if not value:
        return None
    if not value.isascii() or not value.isdecimal():
        raise RunnerError(f"{name} must be a nonnegative decimal integer.")
    return int(value)


def select_capture_targets(backend):
    mode = os.environ.get("DUMP_INPUTS", "auto")
    if mode == "0":
        return []
    if mode not in {"auto", "1"}:
        raise RunnerError("DUMP_INPUTS must be auto, 0, or 1.")

    if explicit := os.environ.get("DUMP_TARGET"):
        target, separator, sampling = explicit.partition(",")
        return [{"target": target, "sampling": sampling if separator else "all"}]

    try:
        configured = json.loads(os.environ.get("BENCH_DUMP_TARGETS", "[]"))
    except json.JSONDecodeError as exc:
        raise RunnerError("Malformed BENCH_DUMP_TARGETS; regenerate the benchmark scripts.") from exc
    if not isinstance(configured, list) or any(not isinstance(item, dict) for item in configured):
        raise RunnerError("Invalid BENCH_DUMP_TARGETS; regenerate the benchmark scripts.")
    selected = [item for item in configured if item.get("backend") in (None, backend)]
    if not selected:
        message = f"No input capture target is configured for attention backend {backend}."
        if mode == "1":
            raise RunnerError(f"{message} Configure --dump-target or set DUMP_TARGET.")
        if configured:
            print(f"{message} Running benchmark without input capture.", flush=True)
    return selected


def main(argv):
    if len(argv) < 3 or argv[1] not in {"prefill", "decode"}:
        raise RunnerError("Pass a SGLang benchmark module, stage, attention backend, and CLI arguments.")
    module, stage, backend, *arguments = argv
    chunk = token_setting("PREFILL_CHUNK_TOKENS") or 0
    targets = select_capture_targets(backend)
    tp = token_setting("BENCH_TP") or 1
    if (chunk or targets) and tp != 1:
        raise RunnerError("Chunked prefill and input capture require TP=1.")
    original_argv = sys.argv
    try:
        sys.argv = [module, *arguments]
        if not chunk and not targets:
            run_module(module, run_name="__main__", alter_sys=True)
            return
        try:
            cli_main = import_module(module).cli_main
        except (ImportError, AttributeError) as exc:
            raise RunnerError(f"Cannot load cli_main from installed SGLang module {module} ({exc}).") from exc
        bench = inspect.getmodule(cli_main)
        if bench is None or not callable(cli_main):
            raise RunnerError(f"Cannot identify the implementation module for {module}.cli_main.")

        with ExitStack() as hooks:
            hooks.enter_context(install_chunked_prefill(
                bench, chunk,
                expected_full=token_setting("EXPECTED_PREFILL_FULL"),
                expected_remainder=token_setting("EXPECTED_PREFILL_REMAINDER"),
            ))
            if targets:
                hooks.enter_context(install_capture(bench, stage, arguments, targets))
            cli_main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (RunnerError, CaptureError, ChunkedPrefillError) as error:
        raise SystemExit(f"SGLang benchmark wrapper: {error}") from None
