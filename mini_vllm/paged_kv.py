"""Layer-local K/V tensors addressed through request-owned block tables."""

from copy import copy

import torch

from .block_pool import BlockPool


class PagedKV:
    def __init__(self, num_blocks, block_size):
        self.pool = BlockPool(num_blocks, block_size)
        self.layers = {}
        self.lengths = {}

    def begin_step(self):
        # Appends only touch positions beyond committed lengths. Metadata is
        # private until every forward succeeds; released blocks are reused next step.
        stage = copy(self)
        stage.pool = copy(self.pool)
        stage.pool.free = self.pool.free.copy()
        stage.pool.tables = self.pool.tables.copy()
        stage.layers = self.layers.copy()
        stage.lengths = self.lengths.copy()
        return stage

    def _spans(self, rid, start, end):
        size = self.pool.block_size
        table = self.pool.tables[rid]
        while start < end:
            logical, offset = divmod(start, size)
            count = min(end - start, size - offset)
            yield table[logical], offset, count
            start += count

    def append(self, rid, layer, keys, values):
        """Append [heads, tokens, dim] for one request and attention layer."""
        if keys.ndim != 3 or keys.shape != values.shape or keys.shape[1] == 0:
            raise ValueError("expected matching nonempty [heads, tokens, dim] key/value tensors")
        start = self.lengths.get((rid, layer), 0)
        end = start + keys.shape[1]
        if self.pool.blocks_for(end) > len(self.pool.tables.get(rid, ())):
            raise ValueError("append exceeds allocated blocks")
        if layer not in self.layers:
            shape = (self.pool.num_blocks, keys.shape[0], self.pool.block_size, keys.shape[2])
            self.layers[layer] = keys.new_empty(shape), values.new_empty(shape)
        k_pool, v_pool = self.layers[layer]
        consumed = 0
        for physical, offset, count in self._spans(rid, start, end):
            dest = slice(offset, offset + count)
            src = slice(consumed, consumed + count)
            k_pool[physical, :, dest].copy_(keys[:, src])
            v_pool[physical, :, dest].copy_(values[:, src])
            consumed += count
        self.lengths[rid, layer] = end

    def read(self, rid, layer, start=0, end=None):
        length = self.lengths.get((rid, layer), 0)
        end = length if end is None else end
        if not 0 <= start < end <= length:
            raise IndexError("KV range outside the request's valid prefix")
        k_pool, v_pool = self.layers[layer]
        keys, values = [], []
        for physical, offset, count in self._spans(rid, start, end):
            span = slice(offset, offset + count)
            keys.append(k_pool[physical, :, span])
            values.append(v_pool[physical, :, span])
        return torch.cat(keys, dim=1), torch.cat(values, dim=1)

    def release(self, rid):
        for layer in self.layers:
            self.lengths.pop((rid, layer), None)
        return self.pool.release(rid)
