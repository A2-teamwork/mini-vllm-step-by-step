import unittest

import numpy as np

from mini_vllm import load_model


class ScriptedBackend:
    max_model_len = 32
    vocab = ["?", "山", "水", "清", "<eos>", "<end>"]
    eos_ids = {4, 5}

    def __init__(self, script):
        self.script = script
        self.calls = []

    def encode(self, prompt):
        ids = [self.vocab.index(char) for char in prompt]
        return ids, [1] * len(ids)

    def forward(self, input_ids, attention_mask):
        self.calls.append((np.array(input_ids).tolist(), np.array(attention_mask).tolist()))
        logits = np.zeros((1, len(input_ids[0]), len(self.vocab)), dtype=np.int32)
        logits[:, :, 0] = 1
        logits[0, -1, self.script[len(self.calls) - 1]] = 2
        return logits

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i not in self.eos_ids)


class GenerateTests(unittest.TestCase):
    def test_last_position_and_new_text(self):
        backend = ScriptedBackend([3, 4])
        engine = load_model(None, backend=backend)
        self.assertEqual(engine.generate("山水", 8), "清")
        self.assertEqual(backend.calls, [
            ([[1, 2]], [[1, 1]]),
            ([[1, 2, 3]], [[1, 1, 1]]),
        ])

    def test_first_step_eos(self):
        backend = ScriptedBackend([5])
        engine = load_model(None, backend=backend)
        trace = engine._generate_ids(*backend.encode("山水"), 8)
        self.assertEqual(trace.new_ids, [5])
        self.assertEqual(trace.stop_reason, "eos")
        self.assertEqual(backend.decode(trace.new_ids), "")
        self.assertEqual(backend.calls, [([[1, 2]], [[1, 1]])])

    def test_eight_full_prefixes(self):
        script = [3, 2, 1, 3, 1, 2, 3, 2]
        backend = ScriptedBackend(script)
        engine = load_model(None, backend=backend)
        ids, mask = backend.encode("山水")
        trace = engine._generate_ids(ids, mask, 8)
        self.assertEqual(trace.stop_reason, "length")
        self.assertEqual(trace.new_ids, script)
        self.assertEqual(trace.input_lengths, list(range(2, 10)))
        self.assertEqual((ids, mask), ([1, 2], [1, 1]))
        self.assertEqual(len(backend.calls), 8)
        for step, (actual_ids, actual_mask) in enumerate(backend.calls):
            with self.subTest(step=step + 1):
                expected_prefix = [1, 2] + script[:step]
                self.assertEqual(actual_ids, [expected_prefix])
                self.assertEqual(actual_mask, [[1] * (2 + step)])
