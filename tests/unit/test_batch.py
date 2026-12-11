import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mini_vllm import load_model
from mini_vllm.execution import last_positions
from mini_vllm.transformers_backend import TransformersBackend
from test_generate import ScriptedBackend


class BatchBackend(ScriptedBackend):
    pad_token_id = 4

    def forward_cached(self, input_ids, attention_mask, position_ids, cache):
        self.calls.append(deepcopy((input_ids, attention_mask, position_ids)))
        # Each column favors its own successor. Reading padding selects EOS.
        successors = np.array([0, 3, 2, 1, 4, 5])
        logits = np.eye(6)[successors[np.asarray(input_ids)]]
        return logits, object() if cache is None else cache


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.backend = BatchBackend([])
        self.engine = load_model(None, backend=self.backend)
        self.prompts = ["山", "山山水"]

    def test_padded_prefill_and_cached_decode(self):
        inputs = [self.backend.encode(p) for p in self.prompts]
        expected = [self.engine._generate_ids(*row, 3).new_ids for row in inputs]
        self.backend.calls.clear()
        traces = self.engine._generate_batch_ids(inputs, 3)
        self.assertEqual([trace.new_ids for trace in traces], expected)
        self.assertEqual(expected, [[3, 1, 3], [2, 2, 2]])
        self.assertEqual(self.backend.calls, [
            ([[4, 4, 1], [1, 1, 2]], [[0, 0, 1], [1, 1, 1]], [[0, 0, 0], [0, 1, 2]]),
            ([[3], [2]], [[0, 0, 1, 1], [1, 1, 1, 1]], [[1], [3]]),
            ([[1], [2]], [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], [[2], [4]]),
        ])
        self.assertEqual([t.input_lengths for t in traces], [[1, 1, 1], [3, 1, 1]])
        self.assertEqual(self.engine.generate_batch(self.prompts, 3), ["清山清", "水水水"])

    def test_logits_shape_and_last_valid_column(self):
        scores = np.arange(36).reshape(2, 3, 6)
        np.testing.assert_array_equal(last_positions(scores, 2, 3), scores[:, 2, :])
        for shape in [(1, 3, 6), (2, 1, 6), (2, 3, 0), (2, 6)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                last_positions(np.zeros(shape), 2, 3)

    def test_zero_and_rejected_batches_do_no_forward(self):
        self.assertEqual(self.engine.generate_batch([], 3), [])
        self.assertEqual(self.engine.generate_batch(self.prompts, 0), ["", ""])
        for prompts, limit in [(["山", ""], 1), (self.prompts, 30), (self.prompts, True)]:
            with self.assertRaises(ValueError):
                self.engine.generate_batch(prompts, limit)
        self.assertEqual(self.backend.calls, [])

    def test_tiny_model_matches_single(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            backend = TransformersBackend.__new__(TransformersBackend)
            backend.model = GPT2LMHeadModel(GPT2Config(
                n_layer=2, n_head=2, n_embd=16, n_positions=8, vocab_size=6)).eval()
        backend.eos_ids = set()
        backend.pad_token_id = 4
        engine = load_model(None, backend=backend, max_model_len=8)
        inputs = [self.backend.encode(p) for p in self.prompts]
        singles = [engine._generate_ids(*row, 3) for row in inputs]
        with patch.object(backend, "forward_cached", wraps=backend.forward_cached) as forward:
            batch = engine._generate_batch_ids(inputs, 3)
        self.assertEqual(forward.call_count, 3)
        self.assertEqual(batch, singles)

    def test_first_eos_and_length_in_both_orders(self):
        self.backend.eos_ids = {3, 4}
        for prompts in [self.prompts, self.prompts[::-1]]:
            with self.subTest(prompts=prompts):
                inputs = [self.backend.encode(p) for p in prompts]
                singles = [self.engine._generate_ids(*row, 3) for row in inputs]
                self.backend.calls.clear()
                traces = self.engine._generate_batch_ids(inputs, 3)
                self.assertEqual(traces, singles)
                a = prompts.index("山")
                b = 1 - a
                self.assertEqual((traces[a].new_ids, traces[a].stop_reason), ([3], "eos"))
                self.assertEqual((traces[b].new_ids, traces[b].stop_reason), ([2, 2, 2], "length"))
                self.assertEqual(len(self.backend.calls), 3)
                for ids, masks, _ in self.backend.calls[1:]:
                    self.assertEqual((ids[a], masks[a][-1]), ([4], 0))
                    self.assertEqual((ids[b], masks[b][-1]), ([2], 1))

    def test_all_eos_releases_batch_after_one_forward(self):
        self.backend.eos_ids = {2, 3}
        traces = self.engine._generate_batch_ids([self.backend.encode(p) for p in self.prompts], 3)
        self.assertEqual([(t.new_ids, t.stop_reason) for t in traces], [([3], "eos"), ([2], "eos")])
        self.assertEqual(len(self.backend.calls), 1)
