import unittest
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mini_vllm import load_model
from mini_vllm.scheduler import FinishedEvent, TokenEvent
from mini_vllm.transformers_backend import TransformersBackend
from test_generate import ScriptedBackend


class CancelTests(unittest.TestCase):
    def setUp(self):
        backend = TransformersBackend.__new__(TransformersBackend)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            backend.model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=8,
                                                       vocab_size=6, n_positions=12)).eval()
        backend.encode = ScriptedBackend([]).encode
        backend.eos_ids = set()
        self.engine = load_model(None, backend=backend, max_model_len=12)
        self.s = self.engine.scheduler(1, num_blocks=2, block_size=2)

    def test_cancel_waiting_and_running_then_reuse(self):
        s = self.s
        b = s.submit("B", "水水", 3)
        a = s.submit("A", "山", 2)
        c = s.submit("C", "清", 3)
        with patch.object(self.engine.backend, "forward_cached", wraps=self.engine.backend.forward_cached) as f:
            first = s.step()
            self.assertEqual((first.waiting, first.forwards), (["A", "C"], [["B"]]))
            self.assertEqual(first.events, [TokenEvent("B", 1, b.new_ids[0])])
            self.assertEqual((s._budget(b), s.pages.pool.tables, len(s.pages.pool.free)), (2, {"B": (0,)}, 1))
            self.assertIsNotNone(b.cache)
            self.assertTrue(s.cancel("A"))
            self.assertTrue(s.cancel("B"))
            stop = s.step()
            self.assertEqual(f.call_count, 1)
            self.assertEqual((stop.forwards, stop.waiting, stop.released), ([], ["C"], {"B": 0}))
            self.assertEqual(stop.events, [FinishedEvent("A", "cancelled"), FinishedEvent("B", "cancelled")])
            self.assertEqual((a.new_ids, b.new_ids), ([], [first.tokens["B"]]))
            self.assertEqual((s.slots, s.pages.pool.tables, s.pages.lengths), ([None], {}, {}))
            self.assertEqual((len(s.pages.pool.free), b.cache, a.cache), (2, None, None))
            reuse = s.step()
            self.assertEqual((reuse.admitted, reuse.forwards, s.pages.pool.tables), ({"C": 0}, [["C"]], {"C": (0,)}))
            remaining = list(s.stream())
            self.assertEqual(f.call_count, 4)
        ref = self.engine._generate_ids(*self.engine.backend.encode("清"), 3)
        self.assertEqual((c.new_ids, c.stop_reason), (ref.new_ids, ref.stop_reason))
        self.assertEqual(remaining[-1], FinishedEvent("C", "length"))

    def test_waiting_cancel_skips_fifo_head(self):
        s = self.s
        a = s.submit("A", "山", 2)
        s.submit("C", "清", 1)
        self.assertTrue(s.cancel("A"))
        result = s.step()
        self.assertEqual((result.admitted, result.forwards, result.released), ({"C": 0}, [["C"]], {"C": 0}))
        self.assertEqual((a.status, a.new_ids, a.stop_reason), ("finished", [], "cancelled"))
