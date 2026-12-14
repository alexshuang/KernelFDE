import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
sys.path.insert(0, str(ASSETS))
from chunked_prefill import ChunkedPrefillError, install_chunked_prefill, resolve_page_size
sys.path.remove(str(ASSETS))


class Tensor(list):
    def __getitem__(self, index):
        if isinstance(index, list):
            return Tensor(self[item] for item in index)
        return super().__getitem__(index)


class PrefixIndices(Tensor):
    dtype = "int64"

    def to(self, dtype):
        assert dtype == self.dtype
        return self


class Request:
    def __init__(self, rid, length):
        self.rid = rid
        self.origin_input_ids = range(length)
        self.prefix_len = 0
        self.extend_end = length
        self.kv = SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None)

    def get_fill_ids(self):
        return self.origin_input_ids[:self.extend_end]


class LegacyRequest:
    def __init__(self, rid, length):
        self.rid = rid
        self.origin_input_ids = range(length)
        self.req_pool_idx = None
        self.mamba_pool_idx = None
        self.prefix_indices = PrefixIndices()
        self.start = 0
        self.end = length

    def set_extend_range(self, start, end):
        self.start = start
        self.end = end

    def get_fill_ids(self):
        return self.origin_input_ids[:self.end]


class PartiallyMigratedRequest(LegacyRequest):
    def __init__(self, rid, length):
        super().__init__(rid, length)
        del self.req_pool_idx
        self.kv = SimpleNamespace(req_pool_idx=None)


class TokenPool:
    def __init__(self):
        self.rows = {}

    def __getitem__(self, location):
        index, selection = location
        return PrefixIndices(self.rows[index][selection])


class Batch:
    def __init__(self, requests, seq_lens, extend_num_tokens):
        self.reqs = requests[:]
        self.seq_lens_cpu = seq_lens[:]
        self.extend_num_tokens = extend_num_tokens
        self.input_ids = object()

    def filter_batch(self, keep_indices):
        assert self.input_ids is None
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.seq_lens_cpu = [self.seq_lens_cpu[i] for i in keep_indices]

    def merge_batch(self, other):
        assert self.input_ids is None and other.input_ids is None
        self.reqs.extend(other.reqs)
        self.seq_lens_cpu.extend(other.seq_lens_cpu)


class Benchmark:
    def __init__(self, page_size=64, drift=False):
        self.pool = TokenPool()
        self.runner = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
            req_to_token_pool=SimpleNamespace(req_to_token=self.pool),
        )
        self.calls = []
        self.ranges = []
        self.drift = drift
        self.torch = SimpleNamespace(
            profiler=SimpleNamespace(record_function=self.record_function),
            cat=lambda tensors, dim: Tensor(value for tensor in tensors for value in tensor),
        )

    @contextlib.contextmanager
    def record_function(self, label):
        self.ranges.append(label)
        yield

    def extend(self, requests, runner):
        intervals = []
        for req in requests:
            legacy = isinstance(req, LegacyRequest)
            holder = req if legacy and not isinstance(req, PartiallyMigratedRequest) else req.kv
            mamba_owner = req if legacy else req.kv
            start, end = (req.start, req.end) if legacy else (req.prefix_len, req.extend_end)
            if holder.req_pool_idx is None:
                holder.req_pool_idx = req.rid
                mamba_owner.mamba_pool_idx = req.rid + 100
                self.pool.rows[holder.req_pool_idx] = []
            row = self.pool.rows[holder.req_pool_idx]
            assert len(row) == start
            if legacy:
                assert req.prefix_indices == row
            row.extend(range(start, end))
            if self.drift and start:
                mamba_owner.mamba_pool_idx += 1
            intervals.append((req.rid, start, end))
        self.calls.append(intervals)
        seq_lens = [end for _, _, end in intervals]
        tokens = Tensor(rid * 10000 + end for rid, _, end in intervals)
        logits = Tensor((rid, end) for rid, _, end in intervals)
        return tokens, logits, Batch(requests, seq_lens, sum(end - start for _, start, end in intervals))


class ChunkedPrefillTests(unittest.TestCase):
    def test_reconstructs_original_decode_batch_and_profiles_exact_workbook_geometry(self):
        bench = Benchmark()
        original_extend = bench.extend
        requests = [Request(rid, 4096) for rid in range(64)]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            with install_chunked_prefill(bench, 6656, expected_full=6656, expected_remainder=2560):
                tokens, logits, final = bench.extend(requests, bench.runner)

        self.assertEqual(bench.extend, original_extend)
        totals = [sum(end - start for _, start, end in call) for call in bench.calls]
        self.assertEqual(totals, [6656] * 39 + [2560])
        self.assertEqual(bench.calls[0], [(0, 0, 4096), (1, 0, 2560)])
        self.assertEqual(bench.calls[-1], [(63, 1536, 4096)])
        self.assertTrue(all(max(end for _, _, end in call) == 4096 for call in bench.calls))
        self.assertEqual(bench.ranges[0], "sglang_prefill_chunk_1_tokens_6656")
        self.assertEqual(bench.ranges[-1], "sglang_prefill_remainder_40_tokens_2560")
        self.assertIn("KV page size: 64", log.getvalue())
        self.assertEqual(final.reqs, requests)
        self.assertEqual(final.seq_lens_cpu, [4096] * 64)
        self.assertEqual(tokens, [rid * 10000 + 4096 for rid in range(64)])
        self.assertEqual(logits, [(rid, 4096) for rid in range(64)])
        self.assertEqual([req.kv.mamba_pool_idx for req in requests], list(range(100, 164)))

    def test_legacy_uses_original_request_pool_row_across_chunks(self):
        bench = Benchmark(page_size=64)
        requests = [LegacyRequest(0, 128), LegacyRequest(1, 128)]
        with contextlib.redirect_stdout(io.StringIO()), install_chunked_prefill(bench, 64):
            tokens, _, batch = bench.extend(requests, bench.runner)
        self.assertEqual(bench.calls, [[(0, 0, 64)], [(0, 64, 128)], [(1, 0, 64)], [(1, 64, 128)]])
        self.assertEqual(tokens, [128, 10128])
        self.assertEqual(batch.reqs, requests)
        self.assertEqual([len(req.prefix_indices) for req in requests], [64, 64])

    def test_legacy_slots_work_with_empty_or_partially_migrated_kv_state(self):
        for layout in ("optional", "bookkeeping_only", "mixed_slots"):
            with self.subTest(layout=layout):
                bench = Benchmark(page_size=64)
                if layout == "mixed_slots":
                    requests = [PartiallyMigratedRequest(rid, 4096) for rid in range(64)]
                else:
                    requests = [LegacyRequest(rid, 4096) for rid in range(64)]
                    for req in requests:
                        req.kv = None if layout == "optional" else SimpleNamespace(kv_allocated_len=0)
                with contextlib.redirect_stdout(io.StringIO()), install_chunked_prefill(
                    bench, 6656, expected_full=6656, expected_remainder=2560,
                ):
                    tokens, _, batch = bench.extend(requests, bench.runner)
                totals = [sum(end - start for _, start, end in round_) for round_ in bench.calls]
                self.assertEqual(totals, [6656] * 39 + [2560])
                self.assertEqual(batch.reqs, requests)
                self.assertEqual(tokens, [rid * 10000 + 4096 for rid in range(64)])
                self.assertEqual([req.mamba_pool_idx for req in requests], list(range(100, 164)))

    def test_rejects_unaligned_plan_and_wrong_expected_tail_before_forward(self):
        bench = Benchmark(page_size=64)
        requests = [Request(0, 128), Request(1, 128)]
        with contextlib.redirect_stdout(io.StringIO()):
            with install_chunked_prefill(bench, 96), self.assertRaisesRegex(ChunkedPrefillError, "page size 64"):
                bench.extend(requests, bench.runner)
            with install_chunked_prefill(bench, 192, expected_remainder=128):
                with self.assertRaisesRegex(ChunkedPrefillError, "remainder of 64 tokens"):
                    bench.extend(requests, bench.runner)
        self.assertEqual(bench.calls, [])

    def test_detects_lost_mamba_state_and_restores_benchmark(self):
        for request in (Request, PartiallyMigratedRequest):
            with self.subTest(request=request):
                bench = Benchmark(drift=True)
                original_extend = bench.extend
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(
                    ChunkedPrefillError, "Mamba slot changed",
                ):
                    with install_chunked_prefill(bench, 64):
                        bench.extend([request(0, 128)], bench.runner)
                self.assertEqual(bench.extend, original_extend)

    def test_unchunked_capture_only_logs_page_once_and_preserves_native_behavior(self):
        bench = Benchmark(page_size=64)
        with contextlib.redirect_stdout(io.StringIO()) as log, install_chunked_prefill(bench, 0):
            for _ in range(2):
                tokens, _, batch = bench.extend([Request(0, 128)], bench.runner)
                self.assertEqual(tokens, [128])
                self.assertIsNotNone(batch.input_ids)
                bench.pool.rows.clear()
        self.assertEqual(log.getvalue().count("KV page size: 64"), 1)
        self.assertEqual(bench.ranges, [])
        self.assertEqual(bench.calls, [[(0, 0, 128)], [(0, 0, 128)]])

    def test_uses_runtime_schedule_page_size_if_pool_does_not_expose_it(self):
        bench = SimpleNamespace(get_schedule=lambda: SimpleNamespace(page_size=32))
        self.assertEqual(resolve_page_size(bench, SimpleNamespace()), 32)


if __name__ == "__main__":
    unittest.main()
