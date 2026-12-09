from dataclasses import dataclass


@dataclass
class _Trace:
    new_ids: list[int]
    input_lengths: list[int]
    stop_reason: str


class Engine:
    def __init__(self, backend):
        self.backend = backend

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        input_ids, attention_mask = self.backend.encode(prompt)
        trace = self._generate_ids(input_ids, attention_mask, max_new_tokens)
        return self.backend.decode(trace.new_ids)

    def _generate_ids(self, input_ids, attention_mask, max_new_tokens):
        """Start from one unpadded request. Keep the caller's initial IDs intact."""
        prefix = list(input_ids)
        mask = list(attention_mask)
        if not prefix or len(prefix) != len(mask) or any(bit != 1 for bit in mask):
            raise ValueError("expected a nonempty, unpadded prompt with a matching mask")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")

        trace = _Trace([], [], "length")
        for _ in range(max_new_tokens):
            trace.input_lengths.append(len(prefix))
            logits = self.backend.forward([prefix], [mask])
            token = int(logits[0, -1].argmax().item())
            prefix.append(token)
            mask.append(1)
            trace.new_ids.append(token)
            if token in self.backend.eos_ids:
                trace.stop_reason = "eos"
                break
        return trace
