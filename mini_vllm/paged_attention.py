"""Transformers attention-cache protocol backed by the scheduler's physical KV blocks."""

import torch
from torch.nn.functional import pad
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDynamicCache


class BlockAttention:
    def bind(self, pages, requests):
        self.pages = pages
        self.owners = [r.request_id for r in requests]
        self.starts = [len(r.prompt_ids) + len(r.new_ids) - 1 if r.new_ids else 0 for r in requests]
        self.past_width = max(self.starts)

    def get_seq_length(self, layer_idx=0):
        return self.past_width

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.past_width + len(cache_position), 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        """Called by the actual attention layer for both prefill and decode."""
        keys, values = [], []
        for row, (rid, start) in enumerate(zip(self.owners, self.starts)):
            if self.pages.lengths.get((rid, layer_idx), 0) != start:
                raise ValueError(f"stale KV prefix for {rid} at layer {layer_idx}")
            self.pages.append(rid, layer_idx, key_states[row], value_states[row])
            k, v = self.pages.read(rid, layer_idx)
            padding = self.past_width - start
            if padding:
                k = pad(k, (0, 0, padding, 0))
                v = pad(v, (0, 0, padding, 0))
            keys.append(k)
            values.append(v)
        return torch.stack(keys), torch.stack(values)


class PagedDynamicCache(BlockAttention, DynamicCache):
    """Full-attention text decoder."""


class PagedQwenCache(BlockAttention, Qwen3_5MoeDynamicCache):
    """The native linear layers still update conv_states and recurrent_states."""


def forward_paged(backend, pages, requests, queries, masks, positions):
    config = backend.model.config
    if config.model_type == "qwen3_5_moe":
        cache = PagedQwenCache(config.get_text_config())
    elif config.model_type == "gpt2" and not config.add_cross_attention:
        cache = PagedDynamicCache(config=config)
    else:
        raise ValueError(f"unsupported paged text decoder: {config.model_type}")
    cache.bind(pages, requests)
    # Packed conv/recurrent tensors must be private: kernels may mutate them in place.
    for field, layer in requests[0].cache or {}:
        getattr(cache, field)[layer] = torch.cat([r.cache[field, layer] for r in requests])
    logits, updated = backend.forward_cached(queries, masks, positions, cache)
    states = [{} for _ in requests]
    if isinstance(updated, PagedQwenCache):
        for field in ("conv_states", "recurrent_states"):
            for layer, tensor in enumerate(getattr(updated, field)):
                if tensor is not None:
                    for row, state in enumerate(states):
                        state[field, layer] = tensor[row:row + 1].clone()
    return logits, states
