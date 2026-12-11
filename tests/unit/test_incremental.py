import unittest
import weakref

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mini_vllm import load_model
from mini_vllm.transformers_backend import TransformersBackend
from test_generate import ScriptedBackend


class PrefixCache(list):
    pass


class CachedScript(ScriptedBackend):
    def __init__(self, script):
        super().__init__(script)
        self.steps = []
        self.handles = []

    def forward_cached(self, input_ids, attention_mask, position_ids, cache):
        if cache is None:
            cache = PrefixCache()
            self.handles.append(weakref.ref(cache))
        cache.extend(input_ids[0])
        self.steps.append((list(input_ids[0]), list(cache), list(attention_mask[0]), list(position_ids[0])))
        scores = super().forward([list(cache)], attention_mask)
        return scores[:, -len(input_ids[0]):], cache


class IncrementalTests(unittest.TestCase):
    def test_steps_and_release_on_length(self):
        backend = CachedScript([3, 2, 1])
        engine = load_model(None, backend=backend)
        full = load_model(None, backend=ScriptedBackend([3, 2, 1]))
        inputs = backend.encode("山水山")
        expected = full._generate_ids(*inputs, 3, use_cache=False, capture_logits=True)
        actual = engine._generate_ids(*inputs, 3, capture_logits=True)
        self.assertEqual(actual.input_lengths, [3, 1, 1])
        self.assertEqual(backend.steps, [
            ([1, 2, 1], [1, 2, 1], [1, 1, 1], [0, 1, 2]),
            ([3], [1, 2, 1, 3], [1, 1, 1, 1], [3]),
            ([2], [1, 2, 1, 3, 2], [1, 1, 1, 1, 1], [4]),
        ])
        self.assertEqual(actual.last_logits, expected.last_logits)
        self.assertEqual((actual.new_ids, actual.stop_reason), (expected.new_ids, "length"))
        self.assertEqual(len(backend.handles), 1)
        self.assertIsNone(backend.handles[0]())

    def test_first_eos_then_independent_request(self):
        backend = CachedScript([5, 3, 4])
        engine = load_model(None, backend=backend)
        trace = engine._generate_ids(*backend.encode("山水山"), 3)
        self.assertEqual((trace.new_ids, trace.stop_reason, trace.input_lengths), ([5], "eos", [3]))
        self.assertIsNone(backend.handles[0]())
        self.assertEqual(engine.generate("水", 3), "清")
        self.assertEqual(backend.steps[1:], [([2], [2], [1], [0]), ([3], [2, 3], [1, 1], [1])])
        self.assertEqual([ref() for ref in backend.handles], [None, None])

    def test_empty_generation_allocates_no_cache(self):
        backend = CachedScript([])
        engine = load_model(None, backend=backend)
        self.assertEqual(engine.generate("山", 0), "")
        with self.assertRaises(ValueError):
            engine.generate("山", backend.max_model_len)
        self.assertEqual((backend.steps, backend.handles), ([], []))

    def test_transformers_fp32_cache(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            config = GPT2Config(n_embd=16, n_head=2, n_layer=2, n_positions=8, vocab_size=6)
            backend = TransformersBackend.__new__(TransformersBackend)
            backend.model = GPT2LMHeadModel(config).eval()
        backend.eos_ids = set()
        engine = load_model(None, backend=backend, max_model_len=8)
        kwargs = dict(input_ids=[1, 2, 1], attention_mask=[1, 1, 1], max_new_tokens=3, capture_logits=True)
        full = engine._generate_ids(**kwargs, use_cache=False)
        cached = engine._generate_ids(**kwargs, use_cache=True)
        self.assertEqual((full.input_lengths, cached.input_lengths), ([3, 4, 5], [3, 1, 1]))
        self.assertEqual(cached.new_ids, full.new_ids)
        np.testing.assert_allclose(cached.last_logits, full.last_logits, atol=1e-5, rtol=1e-5)
