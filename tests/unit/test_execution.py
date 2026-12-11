import unittest
from unittest.mock import patch

import numpy as np

from mini_vllm import load_model
from test_generate import ScriptedBackend


class ExecutionTests(unittest.TestCase):
    def test_previous_request_traces(self):
        for limit, expected, reason in [(1, [3], "length"), (2, [3, 4], "eos")]:
            with self.subTest(limit=limit):
                backend = ScriptedBackend([3, 4])
                engine = load_model(None, backend=backend, max_model_len=4)
                trace = engine._generate_ids(*backend.encode("山水"), limit)
                self.assertEqual((trace.new_ids, trace.stop_reason), (expected, reason))
                self.assertEqual(len(backend.calls), len(expected))
                with self.assertRaises(ValueError):
                    engine.generate("山水", 3)
                self.assertEqual(len(backend.calls), len(expected))

    def test_invalid_logits_at_forward_boundary(self):
        backend = ScriptedBackend([])
        engine = load_model(None, backend=backend)
        for shape in [(2, 6), (2, 2, 6), (1, 1, 6), (1, 2, 0)]:
            with self.subTest(shape=shape), patch.object(backend, "forward", return_value=np.empty(shape)):
                with self.assertRaises(ValueError) as error:
                    engine.generate("山水", 1)
                self.assertIn(str(shape), str(error.exception))
