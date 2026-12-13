"""Dense row assembly for the cache layouts used by the pinned text models."""

from copy import copy

import torch
from torch.nn.functional import pad
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDynamicCache


def _map_tensors(caches, transform):
    """Build a fresh cache container, applying the same row order at every layer."""
    first = caches[0]
    if isinstance(first, DynamicCache) and all(type(layer) is DynamicLayer for layer in first.layers):
        return DynamicCache(ddp_cache_data=[
            (transform([c.layers[i].keys for c in caches], True),
             transform([c.layers[i].values for c in caches], True))
            for i in range(len(first.layers))
        ])
    if isinstance(first, Qwen3_5MoeDynamicCache):
        result = copy(first)
        for field in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
            columns = zip(*(getattr(c, field) for c in caches))
            temporal = field in ("key_cache", "value_cache")
            setattr(result, field, [None if tensors[0] is None else transform(tensors, temporal)
                                    for tensors in columns])
        return result
    raise TypeError(f"unsupported continuous-batch cache layout: {type(first).__name__}")


def merge_cache_rows(caches):
    """Pack independent row caches, left-padding only the KV sequence axis."""
    def merge(tensors, temporal):
        if temporal:
            width = max(t.shape[-2] for t in tensors)
            tensors = [pad(t, (0, 0, width - t.shape[-2], 0)) if t.shape[-2] < width else t
                       for t in tensors]
        return torch.cat(tuple(tensors), dim=0)

    return _map_tensors(caches, merge)


def split_cache_rows(cache, lengths):
    """Give each request independent storage and remove its physical padding."""
    def select(row, length):
        def take(tensors, temporal):
            state = tensors[0][row:row + 1]
            if temporal:
                state = state[..., -length:, :]
            return state.clone()
        return _map_tensors([cache], take)

    return [select(i, length) for i, length in enumerate(lengths)]
