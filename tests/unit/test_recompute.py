import unittest

from mini_vllm import load_model
from test_generate import ScriptedBackend


class RecomputeTests(unittest.TestCase):
    def test_three_full_prefixes(self):
        backend = ScriptedBackend([3, 2, 1])
        engine = load_model(None, backend=backend)
        trace = engine._generate_ids(*backend.encode("山水山"), 3, capture_logits=True)
        self.assertEqual(backend.calls, [
            ([[1, 2, 1]], [[1, 1, 1]]),
            ([[1, 2, 1, 3]], [[1, 1, 1, 1]]),
            ([[1, 2, 1, 3, 2]], [[1, 1, 1, 1, 1]]),
        ])
        self.assertEqual(trace.input_lengths, [3, 4, 5])
        self.assertEqual(trace.last_logits, [
            [1, 0, 0, 2, 0, 0], [1, 0, 2, 0, 0, 0], [1, 2, 0, 0, 0, 0],
        ])
        self.assertEqual((trace.new_ids, trace.stop_reason), ([3, 2, 1], "length"))
