"""Host tests for the single-block DAS interface. No device result is implied."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


ASSETS = Path(__file__).resolve().parents[1] / "skills/sglang-bench-from-xlsx/assets"
sys.path.insert(0, str(ASSETS))
SPEC = importlib.util.spec_from_file_location("module_sglang", ASSETS / "module_sglang.py")
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


def workload(**kwargs):
    result = dict(
        id="r86_draft_decode", family="qwen", phase="draft_decode",
        head_dim=256, v_dim=256, hidden_size=4096, q_heads=16, kv_heads=1,
        dtype="bfloat16", kv_dtype="fp8_e4m3", draft_tokens=3,
        max_context=15, max_tokens=30, max_queries=8, max_requests=2,
        mem_fraction_static=0.85, steps=[{"irrelevant": True}],
    )
    result.update(kwargs)
    return result


class AdapterTests(unittest.TestCase):
    def test_local_only(self):
        case = workload()
        cfg = adapter._config(case)
        self.assertEqual(cfg["architectures"], ["XlsxModuleForCausalLM"])
        self.assertEqual(cfg["num_hidden_layers"], 1)
        self.assertNotIn("steps", cfg["workload"])
        for backend in ("triton", "fa3"):
            opts = adapter._server_options(case, backend, 5, "local")
            self.assertEqual(opts["attention_backend"], backend)
            self.assertEqual(opts["load_format"], "dummy")
            self.assertTrue(opts["skip_tokenizer_init"])
            self.assertEqual(opts["mem_fraction_static"], 0.85)
            self.assertEqual(opts["speculative_num_draft_tokens"], 4)
            self.assertNotIn("page_size", opts)
            self.assertTrue(all(opts[x + "_size"] == 1 for x in ("tp", "dp", "pp", "ep")))
        with self.assertRaises(ValueError):
            adapter._server_options(case, "dsv4", 5, "local")

    def test_draft_decode_substeps_and_extend(self):
        step = dict(query_lens=[1, 1], prefix_lens=[6, 9],
                    position_lens=[6, 9], substep=1)
        self.assertEqual(adapter._layout(workload(), step)[-2:], ([7, 10], [5, 8]))
        self.assertEqual(adapter._layout(workload(family="glm"), step)[-1], [7, 10])
        step.update(query_lens=[4, 4], substep=0)
        self.assertEqual(adapter._layout(workload(phase="draft_extend"), step)[-1], [10, 13])
        self.assertEqual(adapter._layout(workload(phase="target_verify"), step)[-1], [6, 9])
        with self.assertRaisesRegex(ValueError, "decode requires one query"):
            adapter._layout(workload(), step)
        with self.assertRaisesRegex(ValueError, "pool or forward bounds"):
            adapter._layout(workload(phase="prefill", max_context=9), step)

    def test_dspark_separate_width_and_positions(self):
        case = workload(phase="dspark", family="v4", draft_tokens=5,
                        max_queries=10, max_context=131077)
        step = dict(query_lens=[5, 5], prefix_lens=[8, 10],
                    position_lens=[131072, 131072], substep=0)
        logical = adapter._layout(case, step)
        self.assertEqual(logical[2], [131072] * 2)
        self.assertEqual(logical[-1], [8, 10])
        for phase in ("dspark", "target_verify"):
            case["phase"] = phase
            with self.assertRaisesRegex(ValueError, "requires dsv4"):
                adapter._server_options(case, "fa3", 5, "local")
            args = adapter._server_options(case, "dsv4", 5, "local")
            self.assertEqual(args["speculative_num_draft_tokens"], 6)
            self.assertEqual(args["speculative_dspark_block_size"], 5)
        with self.assertRaisesRegex(ValueError, "6 tokens"):
            adapter._layout(case, step)

    def test_independent_page_rounding(self):
        case = workload(max_tokens=18, max_context=9, page_size=8)
        # Two requests of nine tokens each need four physical pages.
        slots = adapter._token_budget(case, 8)
        self.assertGreaterEqual(slots, 32)
        self.assertEqual(slots % 8, 0)
        self.assertEqual(adapter._server_options(case, "triton", 42, "local")["page_size"], 8)

    def test_new_server_args_overlay_and_scheduler_lifecycle(self):
        """Only explicitly supplied overrides survive construction and alignment."""
        for explicit in ({}, {"dsa_prefill_backend": "flashmla_sparse"},
                         {"dsa_decode_backend": "flashmla_kv"},
                         {"dsa_prefill_backend": "triton", "dsa_decode_backend": "triton"}):
            with self.subTest(explicit=explicit):
                case = workload(family="glm", page_size=64, **explicit)
                opts = adapter._server_options(case, "dsa", 7, "local")
                opts["max_total_tokens"] = 1  # force a second construction
                events = []
                inputs = []

                class Args:
                    def __init__(self, **kwargs):
                        inputs.append({k: v for k, v in kwargs.items() if k.startswith("dsa_")})
                        self.max_total_tokens = kwargs["max_total_tokens"]
                        self.page_size = None

                    def resolve_once(self):
                        events.append("resolve")
                        self.view = NS(page_size=64, attention_backend="dsa",
                            dsa_prefill_backend=explicit.get("dsa_prefill_backend", "flashmla_auto"),
                            dsa_decode_backend=explicit.get("dsa_decode_backend", "flashmla_kv"))

                def publish(args, role, ranks):
                    self.assertEqual((role, ranks.world_rank, ranks.gpu_id), ("scheduler", 0, 0))
                    self.assertEqual(args.max_total_tokens, adapter._token_budget(case, 64))
                    events.append("publish")

                def load(args, ports, gpu_id, tp_rank):
                    self.assertEqual((gpu_id, tp_rank), (0, 0))
                    events.append("load")
                    return NS(torch_runner="runner"), None

                bench = NS(ServerArgs=Args, resolving_view=lambda args: args.view,
                           _set_envs_and_config=lambda args: events.append("env"),
                           PortArgs=NS(init_new=lambda args: events.append("ports")),
                           SpawnRanks=NS, spawn_world_rank=lambda args, tp_rank, pp_rank: tp_rank + pp_rank,
                           publish=publish, _init_process_global_configs=lambda: events.append("init"),
                           load_model=load)
                base = NS(attention_backends_of=lambda cfg: (cfg.attention_backend,) * 2)
                with patch.dict(sys.modules, {"sglang.srt.arg_groups.model_override_base": base}):
                    self.assertEqual(adapter._load(bench, opts, case), "runner")
                self.assertEqual(inputs, [explicit, explicit])
                self.assertEqual(events, ["resolve", "resolve", "env", "ports", "publish", "init", "load"])

    def test_glm_resolution_without_loading_weights(self):
        case = workload(family="glm", page_size=64, native={"params": {}},
                        dsa_prefill_backend="flashmla_sparse")
        cfg = NS(dsa_prefill_backend="flashmla_sparse", dsa_decode_backend="flashmla_kv")
        bench = Mock()
        with patch.dict(sys.modules, {"sglang.benchmark": NS(one_batch=bench)}), patch.object(
                adapter, "_resolve_args", return_value=(object(), cfg)) as resolve:
            record = adapter.resolve_dsa(case, seed=9)
        self.assertEqual(record["dsa_decode_backend"], "flashmla_kv")
        self.assertEqual(record["dsa_options"], {"dsa_prefill_backend": "flashmla_sparse"})
        self.assertNotIn("dsa_decode_backend", resolve.call_args.args[1])
        bench.load_model.assert_not_called()
        bench.publish.assert_not_called()

    def test_global_token_count_and_bound_write_window(self):
        class ForwardBatch(NS):
            global_num_token_non_padded_cpu = None
            kv_loc_plan = None

        for enabled in (False, True):
            bench = NS(ForwardBatch=ForwardBatch, torch=Mock(),
                       SpeculativeAlgorithm=NS(NONE="NONE"))
            runner = NS(device="gpu", req_to_token_pool=NS(req_to_token=None),
                        kv_index_translator=Mock())
            counts = NS(CaptureHiddenMode=NS(NULL="NULL"), ForwardMode=NS(EXTEND="EXTEND"),
                        enable_num_token_non_padded=lambda: enabled)
            with patch.dict(sys.modules, {"sglang.srt.model_executor.forward_batch_info": counts}), \
                    patch.object(adapter, "_requests", return_value=([1], [8, 9])):
                batch = adapter._batch(bench, runner, workload(phase="prefill"),
                                       dict(query_lens=[2], prefix_lens=[7]))
            self.assertEqual(batch.global_num_token_non_padded_cpu, 2)
            self.assertEqual(hasattr(batch, "global_num_token_non_padded"), enabled)
            self.assertFalse(hasattr(batch, "num_token_non_padded_cpu"))
            translator = runner.kv_index_translator
            translator.own_plan.assert_called_once_with(batch)
            translator.own_plan.return_value.bind.assert_called_once_with(batch, translator)

    def test_partial_prefix_page_reused_by_allocator(self):
        class Table:
            shape = (3, 12)

            def zero_(self):
                self.data = [[0] * 12 for _ in range(3)]

            def __setitem__(self, idx, values):
                row, cols = idx
                self.data[row][cols] = values

        class Lens(list):
            def to(self, device):
                return self

        def extend(prefix_lens, seq_lens, last_loc, extend_num_tokens, **kwargs):
            self.assertEqual(prefix_lens, [3, 4])
            self.assertEqual(seq_lens, [5, 5])
            self.assertEqual(last_loc, [6, 11])
            self.assertEqual(extend_num_tokens, 3)
            return [7, 12, 16]

        pool = NS(req_to_token=Table(), size=2, clear=lambda: None,
                  alloc=lambda reqs: [1, 2])
        allocator = NS(alloc=lambda n: list(range(4, 4 + n)), clear=lambda: None,
                       alloc_extend=extend)
        runner = NS(device="test", max_total_num_tokens=16, page_size=4,
                    req_to_token_pool=pool, token_to_kv_pool_allocator=allocator)
        torch = NS(full=lambda shape, value, **kw: [value] * shape[0], int64=None,
                   int32=None, tensor=lambda values, **kw: Lens(values),
                   cuda=NS(OutOfMemoryError=MemoryError))
        bench = NS(torch=torch, Req=NS, SamplingParams=NS)
        rows, slots = adapter._requests(bench, runner, [3, 4], [2, 1])
        self.assertEqual(rows, [1, 2])
        self.assertEqual(slots, [7, 12, 16])
        self.assertEqual(pool.req_to_token.data[1][:6], [4, 5, 6, 7, 12, 0])
        self.assertEqual(pool.req_to_token.data[2][:6], [8, 9, 10, 11, 16, 0])
        runner.max_total_num_tokens = 12
        with self.assertRaisesRegex(MemoryError, "16 KV slots"):
            adapter._requests(bench, runner, [3, 4], [2, 1])
        # One shared page plus one private page per request fits in 12 slots.
        def extend_shared(last_loc, **kwargs):
            self.assertEqual(last_loc, [7, 8])
            return [12, 9]
        allocator.alloc_extend = extend_shared
        adapter._requests(bench, runner, [4, 5], [1, 1], shared=4)
        self.assertEqual(pool.req_to_token.data[1][:6], [4, 5, 6, 7, 12, 0])
        self.assertEqual(pool.req_to_token.data[2][:6], [4, 5, 6, 7, 8, 9])
        with self.assertRaisesRegex(ValueError, "shared KV prefix"):
            adapter._requests(bench, runner, [4, 5], [1, 1], shared=3)

    def test_mla_config_patch_is_local_to_external_architecture(self):
        class Config:
            def __init__(self, arch):
                self.hf_config = NS(architectures=[arch])

            def _derive_model_shapes(self):
                self.attention_arch = "mha"

        bench = NS(ModelConfig=Config, get_tokenizer=lambda: 42)
        cls = NS(AttentionArch=NS(MLA="mla"))
        case = workload(head_dim=576, v_dim=512)
        native = Config._derive_model_shapes
        with patch.dict(sys.modules, {"sglang.srt.configs.model_config": cls}):
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                with adapter._loading(bench, case):
                    self.assertIsNone(bench.get_tokenizer("unused"))
                    own, other = Config(adapter.ARCH), Config("Other")
                    own._derive_model_shapes()
                    other._derive_model_shapes()
                    self.assertEqual(own.attention_arch, "mla")
                    self.assertEqual(own.kv_lora_rank, 512)
                    self.assertEqual(own.qk_rope_head_dim, 64)
                    self.assertEqual(other.attention_arch, "mha")
                    raise RuntimeError("aborted")
        self.assertIs(Config._derive_model_shapes, native)
        self.assertEqual(bench.get_tokenizer(), 42)

    def test_dirty_pages_and_shared_cache(self):
        class View:
            def __init__(self, ndim, ptr):
                self.ndim = ndim
                self.data_ptr = lambda: ptr
                self.element_size = lambda: 1
                self.as_bytes = False

            def view(self, dt):
                self.as_bytes = dt == "uint8"
                return self

            def index_select(self, dim, ids):
                return dim, ids

        class Locations(list):
            def __floordiv__(self, page):
                return [item // page for item in self]

        torch = NS(unique=lambda a: sorted(set(a)), uint8="uint8")
        loc = Locations([65, 66, 137])
        k = View(3, 100)
        pool = NS(get_kv_buffer=lambda _: (k, View(3, 100)))
        snap = adapter._snapshot_writes(torch, pool, loc, 64)
        self.assertTrue(k.as_bytes)
        self.assertEqual(snap, [(k, loc, (0, loc))])
        pool.get_kv_buffer = lambda _: (View(4, 100), View(4, 200))
        snap = adapter._snapshot_writes(torch, pool, loc, 64)
        self.assertEqual([indices for _, indices, _ in snap], [[1, 2], [1, 2]])
