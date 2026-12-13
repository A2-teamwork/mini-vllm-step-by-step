"""Exclusive request-owned physical blocks in logical append order."""

from collections import deque


class BlockPool:
    def __init__(self, num_blocks, block_size):
        if any(type(n) is not int or n <= 0 for n in (num_blocks, block_size)):
            raise ValueError("num_blocks and block_size must be positive integers")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free = deque(range(num_blocks))
        self.tables = {}

    def blocks_for(self, tokens):
        if type(tokens) is not int or tokens < 0:
            raise ValueError("tokens must be a nonnegative integer")
        return (tokens + self.block_size - 1) // self.block_size

    def ensure(self, request_id, tokens):
        needed = self.blocks_for(tokens)
        current = self.tables.get(request_id, ())
        extra = needed - len(current)
        if extra > len(self.free):
            return False
        if extra > 0:
            self.tables[request_id] = current + tuple(self.free.popleft() for _ in range(extra))
        return True

    def release(self, request_id):
        blocks = self.tables.pop(request_id, ())
        self.free.extendleft(reversed(blocks))
        return blocks
