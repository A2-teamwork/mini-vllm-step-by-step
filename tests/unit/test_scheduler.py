import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDynamicCache

from mini_vllm import load_model
from mini_vllm.cache_rows import merge_cache_rows, split_cache_rows
from mini_vllm.transformers_backend import TransformersBackend
from test_generate import ScriptedBackend


class HistoryBackend(ScriptedBackend):
    """Return a token derived from the entire row history; B ends on its second step."""

    @staticmethod
    def merge_cache_rows(caches):
        return [row.copy() for cache in caches for row in cache]

    @staticmethod
    def split_cache_rows(cache, lengths):
        assert [len(row) for row in cache] == lengths
        return [[row.copy()] for row in cache]

    def forward_cached(self, ids, masks, positions, cache):
        rows = [[] for _ in ids] if cache is None else cache
        histories = []
        tokens = []
        for row, query, mask, pos in zip(rows, ids, masks, positions, strict=True):
            assert pos == list(range(len(row), len(row) + len(query)))
            row.extend(query)
            assert mask == [0] * (len(mask) - len(row)) + [1] * len(row)
            histories.append(row.copy())
            tokens.append(5 if row[:2] == [2, 2] and len(row) == 3 else sum(row) % 3 + 1)
        self.calls.append((cache is None, histories))
        logits = np.zeros((len(ids), len(ids[0]), 6))
        for i, t in enumerate(tokens):
            logits[i, -1, t] = 1
        return logits, rows


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.backend = HistoryBackend([])
        self.engine = load_model(None, backend=self.backend)
        self.sched = self.engine.scheduler(2)

    def test_single_request_boundaries(self):
        ref = self.engine._generate_ids(*self.backend.encode("山"), 2)
        a = self.sched.submit("A", "山", 2)
        self.assertEqual(a.status, "waiting")
        self.assertEqual(list(self.sched.waiting), [a])
        first = self.sched.step()
        self.assertEqual((first.admitted, first.waiting, first.forwards, first.released),
                         ({"A": 0}, [], [["A"]], {}))
        self.assertEqual((a.status, a.new_ids), ("running", [2]))
        last = self.sched.step()
        self.assertEqual((last.forwards, last.released), ([["A"]], {"A": 0}))
        self.assertEqual((a.new_ids, a.stop_reason, a.status), (ref.new_ids, ref.stop_reason, "finished"))
        self.assertEqual(self.sched.step().forwards, [])

    def test_validation_and_zero_budget(self):
        with self.assertRaises(ValueError):
            self.engine.scheduler(True)
        with self.assertRaises(ValueError):
            self.sched.submit("A", "山", 99)
        r = self.sched.submit("A", "山", 0)
        with self.assertRaises(ValueError):
            self.sched.submit("A", "水", 1)
        step = self.sched.step()
        self.assertEqual((step.forwards, r.new_ids, r.stop_reason, self.backend.calls), ([], [], "length", []))

    def test_late_arrival_shares_real_decode_call(self):
        a = self.sched.submit("A", "山", 6)
        self.sched.step()
        b = self.sched.submit("B", "水水", 4)
        second = self.sched.step()
        self.assertEqual((second.admitted, second.forwards), ({"B": 1}, [["B"], ["A"]]))
        self.assertEqual((a.cache, b.cache), ([[1, 2]], [[2, 2]]))
        third = self.sched.step()
        self.assertEqual(third.forwards, [["A", "B"]])
        self.assertEqual(self.backend.calls[-1], (False, [[1, 2, 1], [2, 2, 2]]))
        self.assertEqual((b.new_ids, b.stop_reason, a.status), ([2, 5], "eos", "running"))
        while a.status != "finished":
            self.sched.step()
        for request in [a, b]:
            ids = request.prompt_ids
            ref = self.engine._generate_ids(ids, [1] * len(ids), request.limit)
            self.assertEqual((request.new_ids, request.stop_reason), (ref.new_ids, ref.stop_reason))

    def test_release_once_and_reuse_without_old_history(self):
        a = self.sched.submit("A", "山", 6)
        events = [self.sched.step()]
        b = self.sched.submit("B", "水水", 4)
        events.append(self.sched.step())
        c = self.sched.submit("C", "清", 2)
        events.append(self.sched.step())
        self.assertEqual((events[-1].waiting, b.cache, c.status), (["C"], None, "waiting"))
        events.append(self.sched.step())
        self.assertEqual((events[-1].admitted, self.backend.calls[-2]), ({"C": 1}, (True, [[3]])))
        events.extend([self.sched.step(), self.sched.step(), self.sched.step()])
        self.assertEqual([e.released for e in events], [{}, {}, {"B": 1}, {}, {"C": 1}, {"A": 0}, {}])
        self.assertEqual([e.forwards for e in events[3:]], [[["C"], ["A"]], [["A", "C"]], [["A"]], []])
        self.assertEqual([e.tokens["A"] for e in events[:6]], [2, 1, 2, 1, 2, 1])
        for r in [a, b, c]:
            self.assertIsNone(r.cache)
            ref = self.engine._generate_ids(r.prompt_ids, [1] * len(r.prompt_ids), r.limit)
            self.assertEqual((r.new_ids, r.stop_reason), (ref.new_ids, ref.stop_reason))
        self.assertEqual(self.sched.slots, [None, None])

    def test_failed_step_is_retryable(self):
        a = self.sched.submit("A", "山", 3)
        self.sched.step()
        b = self.sched.submit("B", "水水", 4)
        with patch.object(self.backend, "split_cache_rows", side_effect=RuntimeError("decode failed")):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                self.sched.step()
        self.assertEqual((a.cache, a.new_ids, b.status, list(self.sched.waiting)), ([[1]], [2], "waiting", [b]))
        self.assertEqual(self.sched.step().tokens, {"A": 1, "B": 2})

    def test_hybrid_cache_roundtrip(self):
        cfg = SimpleNamespace(layer_types=["linear_attention", "full_attention"], num_hidden_layers=2)
        caches = []
        for n in [3, 1]:
            cache = Qwen3_5MoeDynamicCache(cfg)
            cache.key_cache[1] = torch.arange(n).view(1, 1, n, 1) + n
            cache.value_cache[1] = cache.key_cache[1] + 10
            cache.conv_states[0] = torch.full((1, 2, 3), n + 20)
            cache.recurrent_states[0] = torch.full((1, 2, 3, 4), n + 30)
            caches.append(cache)
        packed = merge_cache_rows(caches)
        self.assertEqual(packed.key_cache[1][1].flatten().tolist(), [0, 0, 1])
        rows = split_cache_rows(packed, [3, 1])
        for original, restored in zip(caches, rows):
            for field, layer in [("key_cache", 1), ("value_cache", 1), ("conv_states", 0), ("recurrent_states", 0)]:
                tensor = getattr(restored, field)[layer]
                torch.testing.assert_close(tensor, getattr(original, field)[layer])
                self.assertNotEqual(tensor.untyped_storage().data_ptr(),
                                    getattr(packed, field)[layer].untyped_storage().data_ptr())

    def test_tiny_transformer_dynamic_rows(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            backend = TransformersBackend.__new__(TransformersBackend)
            backend.model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=16,
                                                       vocab_size=6, n_positions=12)).eval()
        backend.encode = self.backend.encode
        backend.eos_ids = set()
        engine = load_model(None, backend=backend, max_model_len=12)
        sched = engine.scheduler(2)
        requests = []
        specs = [("A", "山", 6), ("B", "水水水", 2), ("C", "清", 2)]
        for step in range(6):
            if step < 3:
                requests.append(sched.submit(*specs[step]))
            sched.step()
        for r in requests:
            ref = engine._generate_ids(r.prompt_ids, [1] * len(r.prompt_ids), r.limit)
            self.assertEqual((r.new_ids, r.stop_reason), (ref.new_ids, ref.stop_reason))
