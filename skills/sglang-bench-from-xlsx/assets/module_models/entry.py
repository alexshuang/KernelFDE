"""One native SGLang module. The external model only owns its call boundary."""

from contextlib import nullcontext

import torch
from torch import nn

from module_native import adapter_for
from module_source import BATCH_RESIDUAL, load_native


def describe_tensor(x):
    if x is None:
        return None
    return {"shape": list(x.shape), "dtype": str(x.dtype), "stride": list(x.stride())}


class XlsxModuleForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        case = config.workload
        self.adapter = adapter_for(case["family"])
        cls, self.provenance = load_native(case["native"])
        self.final_read = self.residual_batch = None
        stack = nullcontext()
        if self.provenance.get("layer_stack"):
            # Isolated construction bypasses DAS make_layers(). Bind its stages
            # using the same one-stack context, including EAGLE's parent layer.
            from sglang.srt.layers.layer_boundary import layer_stack
            from sglang.srt.layers.layer_boundary.residual import batch

            if case["family"] == "v4" and self.provenance["actual_class"] in (
                    "DeepseekV4CudaDecoderLayer", "DSparkV4CudaStage"):
                from sglang.srt.models.deepseek_v4_boundary import FinalRead
                self.final_read = FinalRead()
                self.residual_batch = batch
            elif self.provenance["class_name"] in BATCH_RESIDUAL:
                self.residual_batch = batch
            stack = layer_stack(final_read=self.final_read)
        # The adapter uses this installation's communicator and residual API.
        # Do not merge generated flags into older sources that lack layer_stack.
        runtime = dict(case, native=dict(case["native"], source=self.provenance))
        with stack:
            self.layer = self.adapter.build(cls, runtime, quant_config, prefix)
        if type(self.layer) is not cls or getattr(self.layer.forward, "__func__", None) is not cls.forward:
            raise NotImplementedError("Expected the original native layer and its unmodified forward")
        self.observed = {}
        self.inputs = None
        self._snapshots = []
        if case["family"] not in ("vision", "v4"):
            from sglang.srt.layers.radix_attention import RadixAttention
            for sub in self.layer.modules():
                if isinstance(sub, RadixAttention):
                    sub.register_forward_pre_hook(self._observe, with_kwargs=True)

    def _observe(self, module, args, kwargs):
        if "attention" in self.observed:
            return
        self.observed["attention"] = [
            describe_tensor(args[i] if i < len(args) else kwargs.get(key))
            for i, key in enumerate(("q", "k", "v"))
        ]
        self.observed["attention_class"] = type(module).__qualname__
        for key in ("q_rope", "k_rope"):
            if kwargs.get(key) is not None:
                self.observed[key] = describe_tensor(kwargs[key])
        if kwargs.get("topk_indices") is not None:
            self.observed["topk_indices"] = describe_tensor(kwargs["topk_indices"])

    def post_load_weights(self):
        if hasattr(self.adapter, "post_load_weights"):
            self.adapter.post_load_weights(self.layer, self.config.workload)
        elif hasattr(self.layer, "post_load_weights"):
            self.layer.post_load_weights()

    def prepare(self, case, batch):
        self._snapshots.clear()
        self.inputs = None
        self.observed.clear()
        self.inputs = self.adapter.prepare(self.layer, case, batch.positions, batch)
        # Native residual fusion can write into the caller's activation buffers.
        self._snapshots = [(x, x.clone()) for x in self.inputs.values() if torch.is_tensor(x)]
        self.observed["inputs"] = {k: describe_tensor(x) for k, x in self.inputs.items()
                                   if torch.is_tensor(x)}
        self.observed["positions"] = describe_tensor(batch.positions)

    def reset_inputs(self):
        for x, original in self._snapshots:
            x.copy_(original)

    def _invoke(self, positions, forward_batch):
        batch = self.residual_batch
        if batch is None:
            return self.adapter.invoke(self.layer, self.inputs, positions, forward_batch)
        # Updated DAS layers read their residual from the batch. The residual
        # tensor still belongs to the same synthetic handoff and is restored
        # alongside hidden_states before each benchmark/profile/dump forward.
        inputs = self.inputs.copy()
        residual = inputs.pop("residual", None)
        if residual is None:
            batch.start(forward_batch)
        else:
            from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
            from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
            inputs["hidden_states"], forward_batch.residual_stream = ResidualStream.from_handoff(
                inputs["hidden_states"], residual, PLAIN_ADD)
        try:
            hidden = self.adapter.invoke(self.layer, inputs, positions, forward_batch)
            if self.final_read is not None:
                result = batch.read_output(hidden, forward_batch, self.final_read, None)
                if (self.config.workload.get("format") == "sizes"
                        and getattr(self.layer, "hc_pre_from_prev_sublayer", False)
                        and hasattr(result, "materialized")):
                    return result.materialized(self.layer.hc_cfg).residual
                return result
            return batch.fold(hidden, forward_batch)
        finally:
            batch.clear(forward_batch)

    def forward(self, input_ids, positions, forward_batch, **kwargs):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        if self.inputs is None:
            raise RuntimeError("native module invoked before its inputs were prepared")
        hidden = self._invoke(positions, forward_batch)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)


EntryClass = XlsxModuleForCausalLM
