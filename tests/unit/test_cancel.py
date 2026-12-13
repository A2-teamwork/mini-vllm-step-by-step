import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mini_vllm import load_model
from mini_vllm.scheduler import FinishedEvent, TokenEvent
from mini_vllm.paged_kv import PagedKV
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

    def test_cancel_during_last_forward_wins_before_commit(self):
        # Repeat with the same candidate winning by length or by EOS.
        ids, mask = self.engine.backend.encode("水水")
        expected = self.engine._generate_ids(ids, mask, 2)
        for eos in [set(), {expected.new_ids[-1]}]:
            with self.subTest(eos=eos):
                self.engine.backend.eos_ids = eos
                s = self.engine.scheduler(2, num_blocks=4, block_size=2)
                b = s.submit("B", "水水", 1)
                c = s.submit("C", "清", 3)
                # Set the actual first-step candidate as EOS in the EOS scenario.
                if eos:
                    self.engine.backend.eos_ids = {expected.new_ids[0]}
                ref = self.engine._generate_ids(*self.engine.backend.encode("清"), 3)
                ready, proceed = Event(), Event()
                real_forward = self.engine.backend.forward_paged
                def hold_candidate(pages, requests, *args):
                    result = real_forward(pages, requests, *args)
                    if requests == [b]:
                        ready.set()
                        if not proceed.wait(10):
                            raise TimeoutError("test did not release model step")
                    return result
                with patch.object(self.engine.backend, "forward_paged", side_effect=hold_candidate), \
                     patch.object(PagedKV, "release", autospec=True, side_effect=PagedKV.release) as release, \
                     ThreadPoolExecutor(1) as pool:
                    job = pool.submit(s.step)
                    try:
                        self.assertTrue(ready.wait(10))
                        self.assertTrue(s.cancel("B"))
                        self.assertFalse(s.cancel("B"))
                    finally:
                        proceed.set()
                    step = job.result(10)
                    self.assertEqual([e for e in step.events if e.request_id == "B"],
                                     [FinishedEvent("B", "cancelled")])
                    self.assertEqual(step.released["B"], 0)
                    self.assertFalse(s.cancel("B"))
                    list(s.stream())
                    self.assertEqual(sum(call.args[1] == "B" for call in release.call_args_list), 1)
                self.assertEqual((b.new_ids, b.stop_reason), ([], "cancelled"))
                self.assertEqual((c.new_ids, c.stop_reason), (ref.new_ids, ref.stop_reason))

    def test_committed_eos_or_length_survives_late_cancel(self):
        ids, mask = self.engine.backend.encode("水水")
        token = self.engine._generate_ids(ids, mask, 1).new_ids[0]
        for eos, reason in [(set(), "length"), ({token}, "eos")]:
            with self.subTest(reason=reason):
                self.engine.backend.eos_ids = eos
                s = self.engine.scheduler(1, num_blocks=2, block_size=2)
                b = s.submit("B", "水水", 1)
                with patch.object(PagedKV, "release", autospec=True, side_effect=PagedKV.release) as release:
                    stream = s.stream()
                    self.assertEqual(next(stream), TokenEvent("B", 1, token))
                    # Terminal already committed, even though the consumer has not read it.
                    self.assertFalse(s.cancel("B"))
                    self.assertFalse(s.cancel("B"))
                    self.assertEqual(list(stream), [FinishedEvent("B", reason)])
                    self.assertEqual((s.step().events, b.stop_reason), ([], reason))
                    self.assertEqual(release.call_count, 1)
