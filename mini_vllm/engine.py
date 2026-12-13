from dataclasses import dataclass, field
from numbers import Integral

from .execution import last_position, last_positions, next_token_logits


@dataclass
class _Trace:
    new_ids: list[int]
    input_lengths: list[int]
    stop_reason: str
    last_logits: list = field(default_factory=list)


class Engine:
    def __init__(self, backend, *, max_model_len=None):
        self.backend = backend
        model_limit = getattr(backend, "max_model_len", None)
        if max_model_len is None:
            max_model_len = model_limit
        if isinstance(max_model_len, bool) or not isinstance(max_model_len, Integral) or max_model_len < 1:
            raise ValueError("max_model_len must be a positive integer")
        if model_limit is not None and max_model_len > model_limit:
            raise ValueError(f"service window exceeds model limit {model_limit}")
        self.max_model_len = int(max_model_len)

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        input_ids, attention_mask = self.backend.encode(prompt)
        trace = self._generate_ids(input_ids, attention_mask, max_new_tokens)
        return self.backend.decode(trace.new_ids)

    def scheduler(self, capacity, *, num_blocks=None, block_size=16):
        """Create a synchronous, independently driven continuous batch."""
        from .scheduler import Scheduler
        return Scheduler(self, capacity, num_blocks=num_blocks, block_size=block_size)

    def _validate_request(self, prefix, mask, max_new_tokens):
        if not prefix or len(prefix) != len(mask) or any(bit != 1 for bit in mask):
            raise ValueError("expected a nonempty, unpadded prompt with a matching mask")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        max_new_tokens = int(max_new_tokens)
        if len(prefix) + max_new_tokens > self.max_model_len:
            raise ValueError(f"prompt ({len(prefix)}) + max_new_tokens ({max_new_tokens}) "
                             f"exceeds context window ({self.max_model_len})")

    def generate_batch(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        """Greedily decode a fixed batch, preserving the caller's row order."""
        if isinstance(prompts, str):
            raise TypeError("expected a sequence of prompts")
        inputs = [self.backend.encode(prompt) for prompt in prompts]
        return [self.backend.decode(trace.new_ids)
                for trace in self._generate_batch_ids(inputs, max_new_tokens)]

    def _generate_batch_ids(self, inputs, max_new_tokens):
        """Use one model cache with a stable row per request."""
        for ids, bits in inputs:
            self._validate_request(ids, bits, max_new_tokens)
        traces = [_Trace([], [], "length") for _ in inputs]
        if not inputs or max_new_tokens == 0:
            return traces

        lengths = [len(ids) for ids, _ in inputs]
        width = max(lengths)
        pad = getattr(self.backend, "pad_token_id", None)
        if pad is None:
            pad = inputs[0][0][0]  # A valid vocabulary ID for masked slots.
        query, masks, positions = [], [], []
        for ids, _ in inputs:
            padding = width - len(ids)
            query.append([pad] * padding + list(ids))
            masks.append([0] * padding + [1] * len(ids))
            positions.append([0] * padding + list(range(len(ids))))

        cache = None
        for step in range(max_new_tokens):
            logits, cache = self.backend.forward_cached(query, masks, positions, cache)
            if cache is None:
                raise ValueError("forward_cached returned no cache")
            scores = last_positions(logits, len(inputs), len(query[0]))
            tokens = scores.argmax(-1).tolist()
            del scores, logits
            for row, (trace, token) in enumerate(zip(traces, tokens)):
                if trace.stop_reason != "eos":
                    trace.input_lengths.append(lengths[row] if step == 0 else 1)
                    trace.new_ids.append(token)
                    if token in self.backend.eos_ids:
                        trace.stop_reason = "eos"
                live = trace.stop_reason != "eos"
                query[row] = [token if live else pad]
                positions[row] = [lengths[row] + step if live else 0]
                masks[row].append(int(live))
            if all(trace.stop_reason == "eos" for trace in traces):
                break
        return traces

    def _generate_ids(self, input_ids, attention_mask, max_new_tokens, *, capture_logits=False,
                      use_cache=None):
        """Start from one unpadded request. Keep the caller's initial IDs intact."""
        prefix = list(input_ids)
        mask = list(attention_mask)
        self._validate_request(prefix, mask, max_new_tokens)
        trace = _Trace([], [], "length")
        cached_forward = getattr(self.backend, "forward_cached", None)
        if use_cache is None:
            use_cache = cached_forward is not None
        if use_cache and cached_forward is None:
            raise ValueError("backend does not implement forward_cached")
        cache = None
        for _ in range(max_new_tokens):
            if use_cache:
                query = prefix if cache is None else prefix[-1:]
                positions = range(len(mask) - len(query), len(mask))
                logits, cache = cached_forward([query], [mask], [list(positions)], cache)
                if cache is None:
                    raise ValueError("forward_cached returned no cache")
                scores = last_position(logits, len(query))
                trace.input_lengths.append(len(query))
                del logits
            else:
                scores = next_token_logits(self.backend, prefix, mask)
                trace.input_lengths.append(len(prefix))
            if capture_logits:
                # Snapshot only this row; a view would retain the full output tensor.
                trace.last_logits.append(scores.tolist())
            token = int(scores.argmax().item())
            prefix.append(token)
            mask.append(1)
            trace.new_ids.append(token)
            if token in self.backend.eos_ids:
                trace.stop_reason = "eos"
                break
        return trace
