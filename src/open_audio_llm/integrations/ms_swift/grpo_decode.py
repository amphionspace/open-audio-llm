"""Fixed-capacity single-token SDPA decode for legacy Qwen3-ASR GRPO rollouts."""

from contextlib import contextmanager

import torch
from transformers import DynamicCache, StaticCache
from transformers.modeling_outputs import BaseModelOutputWithPast


class _RolloutCache(StaticCache):
    is_compileable = False


class DecodeGraph:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("GRPO_DECODE_GRAPH_CAPACITY must be positive")
        self.capacity = capacity
        self.signature = None
        self.graph = None

    def _allocate(self, decoder, inputs, signature):
        self.graph = None
        self.cache = _RolloutCache(config=decoder.config, max_cache_len=self.capacity)
        self.embeds = torch.empty_like(inputs["inputs_embeds"])
        self.positions = torch.empty_like(inputs["position_ids"], memory_format=torch.contiguous_format)
        self.index = torch.empty_like(inputs["cache_position"])
        self.mask = torch.empty((len(self.embeds), 1, 1, self.capacity), device=self.embeds.device, dtype=torch.bool)
        self.signature = signature

    def _run(self, forward):
        return forward(inputs_embeds=self.embeds, position_ids=self.positions,
                       attention_mask=self.mask, cache_position=self.index,
                       past_key_values=self.cache, use_cache=True).last_hidden_state

    def _capture(self, forward):
        stream = torch.cuda.Stream(device=self.embeds.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run(forward)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.output = self._run(forward)
        self.graph = graph

    def _step(self, forward, inputs):
        mask = inputs["attention_mask"]
        self.embeds.copy_(inputs["inputs_embeds"])
        self.positions.copy_(inputs["position_ids"])
        self.index.copy_(inputs["cache_position"])
        self.mask.zero_()
        self.mask[:, 0, 0, :mask.shape[1]].copy_(mask)
        if self.embeds.is_cuda:
            if self.graph is None:
                self._capture(forward)
            self.graph.replay()
            hidden = self.output.clone()
        else:
            hidden = self._run(forward)
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=self.cache)

    @contextmanager
    def rollout(self, decoder, max_new_tokens):
        original = decoder.forward
        instance_forward = vars(decoder).get("forward")
        active = False
        skipped = False

        def decode(*args, **inputs):
            nonlocal active, skipped
            embeds = inputs.get("inputs_embeds")
            if skipped or args or embeds is None or embeds.shape[1] != 1:
                return original(*args, **inputs)
            if not active:
                previous = inputs.get("past_key_values")
                mask = inputs.get("attention_mask")
                if (decoder.training or torch.is_grad_enabled() or decoder.config._attn_implementation != "sdpa"
                        or type(previous) is not DynamicCache or mask is None or mask.ndim != 2
                        or mask.shape[1] + max_new_tokens - 1 > self.capacity
                        or previous.get_seq_length() != mask.shape[1] - 1
                        or inputs.get("output_attentions") or inputs.get("output_hidden_states")):
                    skipped = True
                    return original(*args, **inputs)
                signature = (id(decoder), embeds.shape, embeds.device, embeds.dtype,
                             tuple(param.data_ptr() for param in decoder.parameters()))
                if signature != self.signature:
                    self._allocate(decoder, inputs, signature)
                for index, layer in enumerate(previous.layers):
                    self.cache.update(layer.keys, layer.values, index)
                active = True
            return self._step(original, inputs)

        decoder.forward = decode
        try:
            yield
        finally:
            if instance_forward is None:
                del decoder.forward
            else:
                decoder.forward = instance_forward
