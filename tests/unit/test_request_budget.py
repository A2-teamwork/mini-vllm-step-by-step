import unittest
from unittest.mock import patch

from mini_vllm import load_model
from test_generate import ScriptedBackend


class BudgetTests(unittest.TestCase):
    def engine(self, script):
        return load_model(None, backend=ScriptedBackend(script), max_model_len=4)

    def test_exact_fit(self):
        engine = self.engine([3])
        self.assertEqual(engine.generate("山水山", 1), "清")
        self.assertEqual(engine.backend.calls, [([[1, 2, 1]], [[1, 1, 1]])])
        engine = self.engine([3])
        trace = engine._generate_ids([1, 2, 1], [1, 1, 1], 1)
        self.assertEqual((trace.new_ids, trace.stop_reason, trace.input_lengths), ([3], "length", [3]))
        self.assertEqual(len(engine.backend.calls), 1)

    def test_full_prompt_zero_budget(self):
        engine = self.engine([])
        self.assertEqual(engine.generate("山水山水", 0), "")
        trace = engine._generate_ids([1, 2, 1, 2], [1] * 4, 0)
        self.assertEqual((trace.new_ids, trace.stop_reason, trace.input_lengths), ([], "length", []))
        self.assertEqual(engine.backend.calls, [])

    def test_over_budget(self):
        for prompt, limit in [("山水山水", 1), ("山水山水山", 0)]:
            with self.subTest(prompt=prompt, limit=limit):
                engine = self.engine([4])
                with self.assertRaises(ValueError):
                    engine.generate(prompt, limit)
                self.assertEqual(engine.backend.calls, [])

    def test_count_encoded_special_token(self):
        engine = self.engine([])
        with patch.object(engine.backend, "encode", return_value=([0, 1, 2, 1], [1] * 4)):
            with self.assertRaises(ValueError):
                engine.generate("山水山", 1)
        self.assertEqual(engine.backend.calls, [])

    def test_invalid_encoding(self):
        for ids, mask in [([], []), ([1, 2], [1]), ([1, 2], [1, 0])]:
            with self.subTest(ids=ids, mask=mask):
                engine = self.engine([])
                with self.assertRaises(ValueError):
                    engine._generate_ids(ids, mask, 0)
                self.assertEqual(engine.backend.calls, [])

    def test_invalid_max_new_tokens(self):
        for limit in [-1, True, False, 1.0, "1", None]:
            with self.subTest(limit=limit):
                engine = self.engine([])
                with self.assertRaises(ValueError):
                    engine.generate("山", limit)
                self.assertEqual(engine.backend.calls, [])

    def test_eos_on_first_or_last_allowed_step(self):
        for ids, budget in [([1], 3), ([1, 2, 1], 1)]:
            with self.subTest(ids=ids, budget=budget):
                engine = self.engine([5])
                trace = engine._generate_ids(ids, [1] * len(ids), budget)
                self.assertEqual((trace.new_ids, trace.stop_reason), ([5], "eos"))
                self.assertEqual(len(engine.backend.calls), 1)

    def test_service_window(self):
        backend = ScriptedBackend([])
        self.assertEqual(load_model(None, backend=backend).max_model_len, backend.max_model_len)
        for cap in [0, -1, True, 2.5, "4", backend.max_model_len + 1]:
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                load_model(None, backend=backend, max_model_len=cap)
