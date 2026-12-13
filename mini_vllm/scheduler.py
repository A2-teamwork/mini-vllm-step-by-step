"""One greedy token per running request at each synchronous step boundary."""

from collections import deque
from dataclasses import dataclass, field
from numbers import Integral
from threading import Lock

from .execution import last_positions


@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    limit: int
    new_ids: list[int] = field(default_factory=list)
    status: str = "waiting"
    stop_reason: str | None = None
    cache: object = field(default=None, repr=False)


@dataclass
class TokenEvent:
    request_id: str
    index: int
    token_id: int


@dataclass
class FinishedEvent:
    request_id: str
    reason: str


@dataclass
class Step:
    waiting: list[str]
    admitted: dict[str, int]
    forwards: list[list[str]]
    tokens: dict[str, int]
    released: dict[str, int]
    events: list[TokenEvent | FinishedEvent] = field(default_factory=list)


class Scheduler:
    def __init__(self, engine, capacity, *, num_blocks=None, block_size=16):
        if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.engine = engine
        self.slots = [None] * int(capacity)
        self.waiting = deque()
        self._ids = set()
        self._step_lock = Lock()
        self._commit_lock = Lock()
        self._live = set()
        self._cancelled = set()
        self.pages = None
        if num_blocks is not None:
            from .paged_kv import PagedKV
            self.pages = PagedKV(num_blocks, block_size)

    def _budget(self, request):
        tokens = len(request.prompt_ids) + request.limit - 1 if request.limit else 0
        return self.pages.pool.blocks_for(tokens)

    def stream(self):
        """Yield committed events. A new model step starts after the prior batch is consumed."""
        while self.waiting or any(self.slots):
            yield from self.step().events

    def submit(self, request_id, prompt, max_new_tokens):
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("expected a unique nonempty request ID")
        ids, mask = self.engine.backend.encode(prompt)
        self.engine._validate_request(ids, mask, max_new_tokens)
        request = Request(request_id, list(ids), int(max_new_tokens))
        if self.pages is not None and self._budget(request) > self.pages.pool.num_blocks:
            raise ValueError("request exceeds total KV block capacity")
        with self._commit_lock:
            if request_id in self._ids:
                raise ValueError("expected a unique nonempty request ID")
            self.waiting.append(request)
            self._ids.add(request_id)
            self._live.add(request_id)
        return request

    def cancel(self, request_id):
        """Queue cancellation; True means this is the first accepted intent."""
        with self._commit_lock:
            if request_id not in self._live or request_id in self._cancelled:
                return False
            self._cancelled.add(request_id)
            return True

    def _finish(self, request, reason, events):
        request.status = "finished"
        request.stop_reason = reason
        request.cache = None
        self._live.remove(request.request_id)
        self._cancelled.discard(request.request_id)
        events.append(FinishedEvent(request.request_id, reason))

    def _decode(self, requests, pages):
        backend = self.engine.backend
        lengths = [len(r.prompt_ids) + len(r.new_ids) for r in requests]
        width = max(lengths)
        queries = [[r.new_ids[-1]] for r in requests]
        masks = [[0] * (width - n) + [1] * n for n in lengths]
        positions = [[n - 1] for n in lengths]
        if pages is not None:
            return self._paged_forward(pages, requests, queries, masks, positions)
        cache = backend.merge_cache_rows([r.cache for r in requests])
        logits, cache = backend.forward_cached(queries, masks, positions, cache)
        tokens = last_positions(logits, len(requests), 1).argmax(-1).tolist()
        return zip(tokens, backend.split_cache_rows(cache, lengths), strict=True)

    def _paged_forward(self, pages, requests, queries, masks, positions):
        for request, pos in zip(requests, positions, strict=True):
            if not pages.pool.ensure(request.request_id, pos[-1] + 1):
                raise RuntimeError("admitted request exceeded its KV reservation")
        logits, states = self.engine.backend.forward_paged(pages, requests, queries, masks, positions)
        tokens = last_positions(logits, len(requests), len(queries[0])).argmax(-1).tolist()
        return zip(tokens, states, strict=True)

    def step(self):
        """Select from the FIFO, execute, then commit; new capacity opens next step."""
        with self._step_lock:
            return self._step()

    def _step(self):
        slots = self.slots.copy()
        with self._commit_lock:
            cancelling = self._cancelled.copy()
            arrivals = iter([r for r in self.waiting if r.request_id not in cancelling])
        admitted = {}
        pages = self.pages.begin_step() if self.pages is not None else None
        if pages is not None:
            credits = pages.pool.num_blocks - sum(self._budget(r) for r in slots if r is not None)
        for index, request in enumerate(slots):
            if request is None:
                request = next(arrivals, None)
                if request is None:
                    break
                if pages is not None:
                    budget = self._budget(request)
                    if budget > credits:
                        break
                    credits -= budget
                slots[index] = request
                admitted[request.request_id] = index

        # Stage outputs before changing the queue or committed request states.
        # The decode backend packs independent storage, including singleton batches.
        pending, forwards, decoding = {}, [], []
        backend = self.engine.backend
        for request in slots:
            if request is None or request.limit == 0 or request.request_id in cancelling:
                continue
            if request.cache is not None:
                decoding.append(request)
                continue
            ids = request.prompt_ids
            if pages is not None:
                result, = self._paged_forward(pages, [request], [ids], [[1] * len(ids)],
                                              [list(range(len(ids)))])
                pending[request.request_id] = result
                forwards.append([request.request_id])
                continue
            logits, cache = backend.forward_cached([ids], [[1] * len(ids)], [list(range(len(ids)))], None)
            if cache is None:
                raise ValueError("prefill returned no cache")
            token = int(last_positions(logits, 1, len(ids))[0].argmax().item())
            pending[request.request_id] = token, cache
            forwards.append([request.request_id])
        if decoding:
            members = [r.request_id for r in decoding]
            pending.update(zip(members, self._decode(decoding, pages), strict=True))
            forwards.append(members)

        with self._commit_lock:
            return self._commit(slots, pages, admitted, pending, forwards)

    def _commit(self, slots, pages, admitted, pending, forwards):
        tokens, released, events = {}, {}, []
        waiting = deque()
        for request in self.waiting:
            if request.request_id in admitted:
                continue
            if request.request_id in self._cancelled:
                self._finish(request, "cancelled", events)
            else:
                waiting.append(request)
        self.waiting = waiting
        for index, request in enumerate(slots):
            if request is None:
                continue
            rid = request.request_id
            request.status = "running"
            if rid in self._cancelled:
                request.stop_reason = "cancelled"
            elif rid in pending:
                token, request.cache = pending[rid]
                tokens[rid] = token
                request.new_ids.append(token)
                events.append(TokenEvent(rid, len(request.new_ids), token))
                if token in self.engine.backend.eos_ids:
                    request.stop_reason = "eos"
            if request.stop_reason is None and len(request.new_ids) == request.limit:
                request.stop_reason = "length"
            if request.stop_reason is not None:
                if pages is not None:
                    pages.release(rid)
                self._finish(request, request.stop_reason, events)
                slots[index] = None
                released[rid] = index
        self.slots = slots
        self.pages = pages
        return Step([r.request_id for r in self.waiting], admitted, forwards, tokens, released, events)
