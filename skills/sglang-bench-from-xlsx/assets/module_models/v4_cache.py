"""DAS V4 page allocation and deterministic synthetic history for one layer."""

from array import array


def swa_ratio(case):
    # A query, the preceding SWA window and up to two partial pages per row.
    required = case["max_queries"] + (128 + 2 * 255) * case["max_requests"]
    ratio = min(1.0, max(0.1, (required + 256) / max(1, case["max_tokens"])))
    # DAS treats exactly 0.8 as "unspecified" and resets it to 0.1 for V4.
    return 1.0 if ratio == 0.8 else ratio


def cache_bytes(case, capacity):
    """Count physical KV, index, compression rings and request maps, not dense K/V."""
    ratio = case["native"]["compress_ratio"]
    pages = capacity // 256
    swa_pages = 1 + int((pages - 1) * swa_ratio(case))
    rows = case["max_requests"] + 1
    spec = case["phase"] in ("target_verify", "dspark")

    def page_bytes(width):
        if case["kv_dtype"] == "bfloat16":
            return width * 1024
        # FP8 NOPE, BF16 RoPE and eight scale bytes, padded to 576B per page.
        return (width * 584 + 575) // 576 * 576

    size = swa_pages * page_bytes(256)
    size += rows * (case["max_context"] + 256) * 4 + capacity * 8
    if ratio:
        size += pages * page_bytes(256 // ratio)
    if ratio in (1, 2):
        # Logical compression slots each own one packed FP4 key and four
        # UE8M0 scales. The allocator reserves an extra physical index page.
        size += (capacity // ratio + 128) * (64 + 4)
        if ratio == 2:
            ring = 1 << (case["draft_tokens"] + 2).bit_length() if spec else 2
            size += (rows * ring + 1) * 2 * 512 * 4
    if ratio == 4:
        size += pages * 64 * (128 + 4)
        size += (2 * swa_pages + 1) * (16 if spec else 8) * (512 + 128) * 4 * 4
    elif ratio == 128:
        size += (rows + 2) * (256 if spec else 128) * 512 * 2 * 4
    return size


def _buffers(pool):
    """Yield DAS-owned data tensors, their logical widths and native writers."""
    yield ("swa", pool.get_swa_raw_buffer(0), pool.swa_kv_pool.page_size, 512,
           pool.set_swa_key_buffer_radix_fused)
    ratio = pool.compression_ratios[0]
    if not ratio:
        return
    yield ("compressed", pool.get_extra_key_buffer(0), pool.get_extra_key_page_size(0), 512,
           pool.set_extra_key_buffer_fused)
    if ratio in (1, 2):
        # The native index pool can have smaller pages than compressed KV.
        # A single FP4 store writes both tensors on split-layout ROCm builds.
        page = pool.get_index_k_page_size(ratio)
        if pool.low_ratio_index_k_is_split(0):
            yield "index_payload", pool.get_index_k_fp4_payload_buffer(0), page, 128, pool.set_index_k_fp4
            yield "index_scale", pool.get_index_k_fp4_scale_buffer(0), page, 128, None
        else:
            yield "index", pool.get_index_k_with_scale_buffer(0), page, 128, pool.set_index_k_fp4
    elif ratio == 4:
        index = pool.c4_indexer_kv_pool
        if index.use_int8_index_k_cache:
            writer = pool.set_index_k_int8_buffer
        elif index.use_fp4_indexer:
            writer = pool.set_index_k_fp4
        else:
            writer = pool.set_index_k_fused
        yield "index", pool.get_index_k_with_scale_buffer(0), pool.get_index_k_page_size(), 128, writer


def _states(pool):
    ratio = pool.compression_ratios[0]
    if ratio in (2, 4, 128):
        yield "compressor", pool.get_attention_compress_states(0)
    if ratio == 4:
        yield "indexer_compressor", pool.get_indexer_compress_states(0)


def init_cache(torch, runner, case):
    """Fill actual packed stores via their own quantizers, leaving page 0 alone."""
    pool = runner.token_to_kv_pool
    if pool.swa_kv_pool is None:
        raise NotImplementedError("V4 history requires a paged SWA pool")
    description = []

    def record(name, buf, page):
        description.append(dict(name=name, shape=list(buf.shape), stride=list(buf.stride()),
                                dtype=str(buf.dtype), page_size=page))

    for name, buf, page, dim, writer in _buffers(pool):
        record(name, buf, page)
        if page <= 0 or (buf.ndim != 2 and name not in ("index_payload", "index_scale")):
            raise NotImplementedError(f"unknown dsv4 {name} layout: {tuple(buf.shape)}")
        if writer is None:
            continue
        # Every native setter receives locations in its own token space.
        # Writing arbitrary bytes would leave NaN FP8 values and invalid scales.
        ratio = pool.compression_ratios[0]
        first = pool.page_size // ratio if name.startswith("index") and ratio in (1, 2) else page
        for start in range(first, buf.shape[0] * page, 8192):
            end = min(buf.shape[0] * page, start + 8192)
            indices = torch.arange(start, end, device=buf.device, dtype=torch.int64)
            values = torch.randn((end - start, dim), device=buf.device, dtype=torch.bfloat16)
            writer(0, indices, values)
    for name, state in _states(pool):
        if state.online:
            raise NotImplementedError("online C128 requires an independent rollback bank")
        data = state.kv_score_buffer.kv_score
        record(name, data, state.ring_size)
        # The final slot is a sentinel and slot zero belongs to padding.
        state.kv_score_buffer[:state.ring_size].clear()
        data[state.ring_size:-1].normal_(std=0.1)
        state.kv_score_buffer[-1].clear()
    return description


def _tail(prefix, query, page):
    """Keep the window prefix page-aligned in both the SWA and full tables."""
    first = max(0, prefix - 128) // page * page
    return prefix + query - first


def requests(bench, runner, prefix, query):
    """Allocate each full logical row and the live SWA tail on the native allocator."""
    torch, device = bench.torch, runner.device
    pool, allocator = runner.req_to_token_pool, runner.token_to_kv_pool_allocator
    if not hasattr(allocator, "alloc_extend_swa_tail"):
        raise NotImplementedError("V4 requires a DAS SWA tail allocator")
    if len(prefix) != len(query) or not query or min(prefix) < 0 or min(query) < 1:
        raise ValueError("invalid dsv4 request lengths")
    lengths = [p + q for p, q in zip(prefix, query)]
    if max(lengths) > pool.req_to_token.shape[1]:
        raise ValueError("dsv4 request table cannot contain the full context")
    pool.clear()
    allocator.clear()
    pool.req_to_token.zero_()
    sampling = bench.SamplingParams(temperature=0, max_new_tokens=1)
    rows = pool.alloc([bench.Req(rid=str(i), origin_input_text="", origin_input_ids=array("q", [1]),
                                 sampling_params=sampling) for i in range(len(lengths))])
    if rows is None:
        raise torch.cuda.OutOfMemoryError("V4 request table exhausted")
    zeros = torch.zeros(1, dtype=torch.int32, device="cpu")
    last = torch.full((1,), -1, dtype=torch.int64, device=device)
    locations = []
    for row, length, p, q in zip(rows, lengths, prefix, query):
        seq = torch.tensor([length], dtype=torch.int32, device="cpu")
        slots = allocator.alloc_extend_swa_tail(
            prefix_lens=zeros.to(device), prefix_lens_cpu=zeros, seq_lens=seq.to(device),
            seq_lens_cpu=seq, last_loc=last, extend_num_tokens=length,
            swa_tail_len=_tail(p, q, runner.page_size))
        if slots is None:
            raise torch.cuda.OutOfMemoryError("insufficient V4 full or SWA pages at original scale")
        pool.req_to_token[row, :length] = slots
        locations.append(slots[p:])
    return rows, torch.cat(locations)


def snapshot(torch, runner, batch):
    """Protect touched pages and compressor ring state across timed repetitions."""
    pool = runner.token_to_kv_pool
    locations = batch.out_cache_loc.long()
    full_pages = torch.unique(locations // runner.page_size)
    swa = pool.translate_loc_from_full_to_swa(locations).long()
    if bool((swa <= 0).any()):
        raise RuntimeError("missing SWA mapping for a dsv4 write")
    saved = []

    def save(data, indices):
        if data.element_size() == 1:
            data = data.view(torch.uint8)
        saved.append((data, indices, data.index_select(0, indices)))

    for name, buf, page, _, _ in _buffers(pool):
        if name == "swa":
            indices = torch.unique(swa // page)
        elif name.startswith("index") and pool.compression_ratios[0] in (1, 2):
            # C1/C2 use a separate index page size. Translate touched slots,
            # not page numbers, across the two page geometries.
            indices = torch.unique(locations // pool.compression_ratios[0] // page)
        else:
            indices = full_pages
        save(buf, indices)
    for _, state in _states(pool):
        # Save whole rings: a C4 overlap and a C128 verify window can update
        # more than the final token's own position.
        if pool.compression_ratios[0] == 4:
            owners = torch.unique(swa // state.swa_page_size)
        else:
            owners = batch.req_pool_indices.long()
        offsets = torch.arange(state.ring_size, device=owners.device, dtype=torch.int64)
        rows = (owners[:, None] * state.ring_size + offsets).flatten()
        save(state.kv_score_buffer.kv_score, rows)
    return saved
