import unittest
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mini_vllm import load_model
from mini_vllm.transformers_backend import TransformersBackend
from test_generate import ScriptedBackend


class PagedSchedulerTests(unittest.TestCase):
    def setUp(self):
        backend = TransformersBackend.__new__(TransformersBackend)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            backend.model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=16,
                                                       vocab_size=6, n_positions=12)).eval()
        backend.encode = ScriptedBackend([]).encode
        backend.eos_ids = set()
        self.engine = load_model(None, backend=backend, max_model_len=12)

    def test_timeline_noncontiguous_and_slot_reuse(self):
        reference = self.engine.scheduler(2)
        sched = self.engine.scheduler(2, num_blocks=3, block_size=2)
        rows, refs = [], []
        specs = [("A", "山", 4), ("B", "水", 2), ("C", "清", 2)]
        tables = [{"A": (0,)}, {"A": (0,), "B": (1,)}, {"A": (0, 2)}, {"C": (1,)}, {}]
        for i, expected in enumerate(tables):
            if i < 3:
                rows.append(sched.submit(*specs[i]))
                refs.append(reference.submit(*specs[i]))
            self.assertEqual(sched.step(), reference.step())
            self.assertEqual(sched.pages.pool.tables, expected)
            for row, ref in zip(rows, refs):
                self.assertEqual((row.new_ids, row.stop_reason), (ref.new_ids, ref.stop_reason))
                if row.status == "running":
                    self.assertEqual(row.cache, {})
                    for layer in range(2):
                        k, v = sched.pages.read(row.request_id, layer)
                        torch.testing.assert_close(k, ref.cache.layers[layer].keys[0])
                        torch.testing.assert_close(v, ref.cache.layers[layer].values[0])
        self.assertEqual(len(sched.pages.pool.free), 3)

    def test_temporary_shortage_resolves_at_release(self):
        sched = self.engine.scheduler(2, num_blocks=2, block_size=2)
        a = sched.submit("A", "山", 4)
        b = sched.submit("B", "水", 2)
        for _ in range(4):
            event = sched.step()
            self.assertEqual((event.waiting, event.forwards), (["B"], [["A"]]))
        self.assertEqual((a.status, event.released), ("finished", {"A": 0}))
        self.assertEqual(sched.step().admitted, {"B": 0})
        self.assertEqual(sched.step().released, {"B": 0})
        self.assertEqual((b.stop_reason, len(b.new_ids)), ("length", 2))

    def test_impossible_request_rejected_before_queueing(self):
        sched = self.engine.scheduler(1, num_blocks=1, block_size=2)
        with self.assertRaisesRegex(ValueError, "total KV block capacity"):
            sched.submit("X", "山", 3)
        self.assertEqual(list(sched.waiting), [])
        self.assertEqual(sched.pages.pool.tables, {})
        r = sched.submit("X", "山山山", 0)
        self.assertEqual(sched.step().forwards, [])
        self.assertEqual(r.stop_reason, "length")

    def test_failure_after_page_write_can_retry(self):
        sched = self.engine.scheduler(2, num_blocks=3, block_size=2)
        a = sched.submit("A", "山", 4)
        sched.step()
        before = sched.pages.read("A", 0)
        b = sched.submit("B", "水", 2)
        forward = self.engine.backend.forward_paged
        def fail_after_decode(pages, requests, *args):
            result = forward(pages, requests, *args)
            if requests[0] is a:
                raise RuntimeError("after attention update")
            return result
        with patch.object(self.engine.backend, "forward_paged", side_effect=fail_after_decode):
            with self.assertRaisesRegex(RuntimeError, "after attention"):
                sched.step()
        self.assertEqual((sched.pages.pool.tables, b.status), ({"A": (0,)}, "waiting"))
        self.assertEqual(sched.pages.lengths, {("A", 0): 1, ("A", 1): 1})
        torch.testing.assert_close(sched.pages.read("A", 0), before)
        self.assertEqual(sched.step().admitted, {"B": 1})

    def test_early_eos_returns_blocks_immediately(self):
        ids, mask = self.engine.backend.encode("山水山")
        token = self.engine._generate_ids(ids, mask, 1).new_ids[0]
        self.engine.backend.eos_ids = {token}
        sched = self.engine.scheduler(1, num_blocks=3, block_size=2)
        r = sched.submit("A", "山水山", 3)
        self.assertEqual(sched.step().released, {"A": 0})
        self.assertEqual((r.new_ids, r.stop_reason), ([token], "eos"))
        self.assertEqual((sched.pages.lengths, len(sched.pages.pool.free)), ({}, 3))
