import unittest

import numpy as np

from mini_vllm import load_model
from test_generate import ScriptedBackend


class HistoryBackend(ScriptedBackend):
    """Return a token derived from the entire row history; B ends on its second step."""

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
