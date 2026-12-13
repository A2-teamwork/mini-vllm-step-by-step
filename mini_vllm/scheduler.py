"""One greedy token per running request at each synchronous step boundary."""

from collections import deque
from dataclasses import dataclass, field
from numbers import Integral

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
class Step:
    waiting: list[str]
    admitted: dict[str, int]
    forwards: list[list[str]]
    tokens: dict[str, int]
    released: dict[str, int]


class Scheduler:
    def __init__(self, engine, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.engine = engine
        self.slots = [None] * int(capacity)
        self.waiting = deque()
        self._ids = set()

    def submit(self, request_id, prompt, max_new_tokens):
        if not isinstance(request_id, str) or not request_id or request_id in self._ids:
            raise ValueError("expected a unique nonempty request ID")
        ids, mask = self.engine.backend.encode(prompt)
        self.engine._validate_request(ids, mask, max_new_tokens)
        request = Request(request_id, list(ids), int(max_new_tokens))
        self.waiting.append(request)
        self._ids.add(request_id)
        return request

    def _decode(self, requests):
        backend = self.engine.backend
        lengths = [len(r.prompt_ids) + len(r.new_ids) for r in requests]
        width = max(lengths)
        queries = [[r.new_ids[-1]] for r in requests]
        masks = [[0] * (width - n) + [1] * n for n in lengths]
        positions = [[n - 1] for n in lengths]
        cache = backend.merge_cache_rows([r.cache for r in requests])
        logits, cache = backend.forward_cached(queries, masks, positions, cache)
        tokens = last_positions(logits, len(requests), 1).argmax(-1).tolist()
        return zip(tokens, backend.split_cache_rows(cache, lengths), strict=True)

    def step(self):
        """Select from the FIFO, execute, then commit; new capacity opens next step."""
        slots = self.slots.copy()
        arrivals = iter(self.waiting)
        admitted = {}
        for index, request in enumerate(slots):
            if request is None:
                request = next(arrivals, None)
                if request is None:
                    break
                slots[index] = request
                admitted[request.request_id] = index

        # Stage outputs before changing the queue or committed request states.
        # The decode backend packs independent storage, including singleton batches.
        pending, forwards, decoding = {}, [], []
        backend = self.engine.backend
        for request in slots:
            if request is None or request.status == "finished" or request.limit == 0:
                continue
            if request.cache is not None:
                decoding.append(request)
                continue
            ids = request.prompt_ids
            logits, cache = backend.forward_cached([ids], [[1] * len(ids)], [list(range(len(ids)))], None)
            if cache is None:
                raise ValueError("prefill returned no cache")
            token = int(last_positions(logits, 1, len(ids))[0].argmax().item())
            pending[request.request_id] = token, cache
            forwards.append([request.request_id])
        if decoding:
            members = [r.request_id for r in decoding]
            pending.update(zip(members, self._decode(decoding), strict=True))
            forwards.append(members)

        for _ in admitted:
            self.waiting.popleft()
        tokens, released = {}, {}
        for index, request in enumerate(slots):
            if request is None or request.status == "finished":
                continue
            rid = request.request_id
            request.status = "running"
            if rid in pending:
                token, request.cache = pending[rid]
                tokens[rid] = token
                request.new_ids.append(token)
                if token in backend.eos_ids:
                    request.stop_reason = "eos"
            if request.stop_reason is None and len(request.new_ids) == request.limit:
                request.stop_reason = "length"
            if request.stop_reason is not None:
                request.status = "finished"
                request.cache = None
        if all(r is None or r.status == "finished" for r in slots):
            for index, request in enumerate(slots):
                if request is not None:
                    released[request.request_id] = index
                    slots[index] = None
        self.slots = slots
        return Step([r.request_id for r in self.waiting], admitted, forwards, tokens, released)
