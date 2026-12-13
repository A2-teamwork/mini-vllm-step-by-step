import unittest

from mini_vllm import load_model
from mini_vllm.scheduler import FinishedEvent, TokenEvent
from test_scheduler import HistoryBackend


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.engine = load_model(None, backend=HistoryBackend([]))
        self.scheduler = self.engine.scheduler(2)

    def test_first_token_before_completion_and_interleaved_ids(self):
        traces = {}
        for rid, prompt, limit in [("B", "水水", 4), ("C", "清", 3)]:
            traces[rid] = self.engine._generate_ids(*self.engine.backend.encode(prompt), limit)
            self.scheduler.submit(rid, prompt, limit)
        events = self.scheduler.stream()
        first = next(events)
        self.assertEqual(first, TokenEvent("B", 1, 2))
        self.assertEqual(self.scheduler.slots[0].status, "running")
        self.assertEqual(self.scheduler.slots[0].new_ids, [2])
        observed = [first, *events]
        self.assertEqual(observed[:5], [first, TokenEvent("C", 1, 1), TokenEvent("B", 2, 5),
                                        FinishedEvent("B", "eos"), TokenEvent("C", 2, 2)])
        for rid, trace in traces.items():
            self.assertEqual([e for e in observed if e.request_id == rid], [
                *(TokenEvent(rid, i, t) for i, t in enumerate(trace.new_ids, 1)),
                FinishedEvent(rid, trace.stop_reason),
            ])
        self.assertEqual(self.scheduler.step().events, [])

    def test_zero_budget_has_only_terminal_event(self):
        self.scheduler.submit("A", "山", 0)
        self.assertEqual(list(self.scheduler.stream()), [FinishedEvent("A", "length")])
        self.assertEqual(self.engine.backend.calls, [])
