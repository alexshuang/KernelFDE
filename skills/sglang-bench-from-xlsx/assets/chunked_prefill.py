"""Keep the one_batch decode loop and give its prefill an aggregate token budget."""

from contextlib import contextmanager, nullcontext
from functools import wraps
from typing import NamedTuple


class ChunkedPrefillError(RuntimeError):
    """The benchmark cannot honor the requested prefill geometry."""


class RequestRange(NamedTuple):
    index: int
    start: int
    end: int


def resolve_page_size(bench, model_runner):
    """Read the page size from the initialized worker, if available."""
    allocator = getattr(model_runner, "token_to_kv_pool_allocator", None)
    for owner in (allocator, model_runner):
        page_size = getattr(owner, "page_size", None)
        if isinstance(page_size, int) and page_size > 0:
            return page_size
    get_schedule = getattr(bench, "get_schedule", None)
    if callable(get_schedule):
        page_size = getattr(get_schedule(), "page_size", None)
        if isinstance(page_size, int) and page_size > 0:
            return page_size
    page_size = getattr(getattr(model_runner, "server_args", None), "page_size", None)
    return page_size if isinstance(page_size, int) and page_size > 0 else None


def _plan_rounds(lengths, budget, page_size):
    if not lengths or min(lengths) <= 0:
        raise ChunkedPrefillError("Chunked prefill needs nonempty prompts.")
    rounds = []
    ranges = []
    remaining = budget
    for index, length in enumerate(lengths):
        start = 0
        while start < length:
            end = min(start + remaining, length)
            if end < length and end % page_size != 0:
                raise ChunkedPrefillError(
                    f"Aggregate budget {budget} would split request {index} at token {end}, "
                    f"which is not aligned to the effective KV page size {page_size}."
                )
            ranges.append(RequestRange(index, start, end))
            remaining -= end - start
            if remaining == 0:
                rounds.append((budget, ranges))
                ranges = []
                remaining = budget
            start = end
    if ranges:
        rounds.append((budget - remaining, ranges))
    return rounds


def _slots(req):
    kv = getattr(req, "kv", None)
    # SGLang moved the request row and Mamba slot into Req.kv separately.
    request_owner = kv if hasattr(kv, "req_pool_idx") else req
    mamba_owner = kv if hasattr(kv, "mamba_pool_idx") else req
    if not hasattr(request_owner, "req_pool_idx"):
        raise ChunkedPrefillError(
            f"Unrecognized SGLang request pool fields on {type(req).__qualname__} "
            f"(kv: {type(kv).__qualname__}). Expected req_pool_idx on the request or its KV state."
        )
    return request_owner.req_pool_idx, getattr(mamba_owner, "mamba_pool_idx", None)


def _set_request_range(req, model_runner, start, end, req_slot):
    req.logprob_start_len = -1
    set_range = getattr(req, "set_extend_range", None)
    if callable(set_range) and hasattr(req, "prefix_indices"):
        if start:
            indices = model_runner.req_to_token_pool.req_to_token[req_slot, :start]
            req.prefix_indices = indices.to(req.prefix_indices.dtype)
        elif len(req.prefix_indices):
            raise ChunkedPrefillError("A fresh prefill request already has cached prefix indices.")
        set_range(start, end)
    elif hasattr(req, "prefix_len") and hasattr(req, "extend_end"):
        req.prefix_len = start
        req.extend_end = end
    else:
        raise ChunkedPrefillError("Unrecognized SGLang request prefill range fields.")
    fill_ids = getattr(req, "get_fill_ids", None)
    if not callable(fill_ids) or len(fill_ids()) != end:
        raise ChunkedPrefillError(f"SGLang did not set the requested prefill range {start}:{end}.")


def _same_requests(actual, expected):
    return len(actual) == len(expected) and all(a is b for a, b in zip(actual, expected))


def _sequence_lengths(batch):
    lengths = getattr(batch, "seq_lens_cpu", None)
    if lengths is None:
        raise ChunkedPrefillError("SGLang did not report the CPU sequence lengths for prefill.")
    return lengths.tolist() if hasattr(lengths, "tolist") else list(lengths)


def _run_rounds(bench, extend, reqs, model_runner, lengths, rounds, budget):
    record_function = getattr(getattr(bench.torch, "profiler", None), "record_function", None)
    completions = []
    completed_batch = None
    for number, (tokens, ranges) in enumerate(rounds, start=1):
        active = [reqs[item.index] for item in ranges]
        before_slots = [_slots(req) for req in active]
        for req, item, (req_slot, _) in zip(active, ranges, before_slots):
            if bool(item.start) != (req_slot is not None):
                raise ChunkedPrefillError(f"Unexpected KV slot for request {item.index} at token {item.start}.")
            _set_request_range(req, model_runner, item.start, item.end, req_slot)

        part = "chunk" if tokens == budget else "remainder"
        label = f"sglang_prefill_{part}_{number}_tokens_{tokens}"
        with record_function(label) if callable(record_function) else nullcontext():
            next_tokens, logits, batch = extend(active, model_runner)
        if not _same_requests(batch.reqs, active):
            raise ChunkedPrefillError("SGLang changed the request order in a prefill round.")
        expected_lengths = [item.end for item in ranges]
        actual_lengths = _sequence_lengths(batch)
        if batch.extend_num_tokens != tokens or actual_lengths != expected_lengths:
            raise ChunkedPrefillError(
                f"Prefill round {number} expected {tokens} input tokens and sequence lengths "
                f"{expected_lengths}, got {batch.extend_num_tokens} tokens and {actual_lengths}."
            )
        for req, item, before in zip(active, ranges, before_slots):
            after = _slots(req)
            changed = item.start and any(a is not b and a != b for a, b in zip(after, before))
            if after[0] is None or changed:
                raise ChunkedPrefillError(f"KV or Mamba slot changed while extending request {item.index}.")

        finished = [index for index, item in enumerate(ranges) if item.end == lengths[item.index]]
        if not finished:
            continue
        if len(next_tokens) != len(active) or (logits is not None and len(logits) != len(active)):
            raise ChunkedPrefillError("Prefill sampling must return one token and logit row per active request.")
        if len(rounds) > 1:
            # Extend input IDs are flat token rows. Decode will supply new request-aligned IDs.
            batch.input_ids = None
        if len(finished) != len(active):
            next_tokens = next_tokens[finished]
            logits = logits[finished] if logits is not None else None
            batch.filter_batch(keep_indices=finished)
        completions.append((next_tokens, logits))
        if completed_batch is None:
            completed_batch = batch
        else:
            completed_batch.merge_batch(batch)

    if (
        completed_batch is None
        or not _same_requests(completed_batch.reqs, reqs)
        or _sequence_lengths(completed_batch) != lengths
    ):
        raise ChunkedPrefillError("Completed prefill requests are missing or out of order before decode.")
    if len(completions) == 1:
        next_tokens, logits = completions[0]
        return next_tokens, logits, completed_batch
    token_parts, logit_parts = zip(*completions)
    if any(value is None for value in logit_parts) and not all(value is None for value in logit_parts):
        raise ChunkedPrefillError("Prefill did not return a consistent set of logit rows.")
    logits = bench.torch.cat(logit_parts, dim=0) if logit_parts[0] is not None else None
    return bench.torch.cat(token_parts, dim=0), logits, completed_batch


@contextmanager
def install_chunked_prefill(bench, chunk_tokens, expected_full=None, expected_remainder=None):
    """Temporarily wrap bench.extend with FIFO prefill and retain its native decode."""
    if chunk_tokens < 0:
        raise ChunkedPrefillError("Prefill token budget must be nonnegative.")
    if chunk_tokens == 0 and (expected_full is not None or expected_remainder is not None):
        raise ChunkedPrefillError("A prefill token budget is needed to check chunk geometry.")
    extend = getattr(bench, "extend", None)
    if not callable(extend):
        raise ChunkedPrefillError("Installed SGLang one_batch has no supported extend hook.")
    logged_page_size = False

    @wraps(extend)
    def chunked_extend(reqs, model_runner):
        nonlocal logged_page_size
        page_size = resolve_page_size(bench, model_runner)
        if not logged_page_size:
            print(f"SGLang effective KV page size: {page_size or 'unavailable'}", flush=True)
            logged_page_size = True
        if chunk_tokens == 0:
            return extend(reqs, model_runner)
        if page_size is None:
            raise ChunkedPrefillError("Could not read the effective SGLang KV page size for chunked prefill.")
        if not hasattr(bench, "torch"):
            raise ChunkedPrefillError("Chunked prefill requires the SGLang PyTorch benchmark path.")
        lengths = [len(req.origin_input_ids) for req in reqs]
        rounds = _plan_rounds(lengths, chunk_tokens, page_size)
        full_rounds = sum(tokens == chunk_tokens for tokens, _ in rounds)
        full = chunk_tokens if full_rounds else 0
        remainder = rounds[-1][0] if rounds[-1][0] != chunk_tokens else 0
        if (expected_full is not None and expected_full != full) or (
            expected_remainder is not None and expected_remainder != remainder
        ):
            raise ChunkedPrefillError(
                f"Prefill plan has full chunks of {full} tokens and a remainder of {remainder} tokens, "
                f"expected {expected_full} and {expected_remainder}."
            )
        print(f"Prefill plan: {full_rounds} full chunks of {full} tokens; remainder {remainder} tokens.", flush=True)
        return _run_rounds(bench, extend, reqs, model_runner, lengths, rounds, chunk_tokens)

    bench.extend = chunked_extend
    try:
        yield
    finally:
        bench.extend = extend
