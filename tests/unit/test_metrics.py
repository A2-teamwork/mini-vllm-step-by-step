import unittest

from experiments.benchmark_service import Metrics


class MetricTests(unittest.TestCase):
    def test_ttft_and_tokens_per_second(self):
        ticks = iter([10_125_000_000] * 8 + [12_000_000_000])
        metrics = Metrics(clock=lambda: next(ticks))
        metrics.receive("C", 10_000_000_000)
        for index in range(1, 9):
            metrics.deliver({"request_id": "C", "token_id": 7, "index": index})
        metrics.deliver({"request_id": "C", "reason": "length"})
        report = metrics.report()
        self.assertEqual(report["ttft_ms"], {"C": 125})
        self.assertEqual((report["tokens"], report["tokens_per_second"]), (8, 4))

    def test_cancelled_prefix_counts_and_queued_cancel_has_no_ttft(self):
        ticks = iter([10_125_000_000, 11_000_000_000, 12_000_000_000])
        metrics = Metrics(clock=lambda: next(ticks))
        metrics.receive("B", 10_000_000_000)
        metrics.receive("A", 10_010_000_000)
        metrics.deliver({"request_id": "B", "index": 1, "token_id": 3})
        for rid in ["A", "B"]:
            metrics.deliver({"request_id": rid, "reason": "cancelled"})
        report = metrics.report()
        self.assertEqual(report["ttft_ms"], {"A": None, "B": 125})
        self.assertEqual((report["tokens"], report["tokens_per_second"]), (1, 0.5))
        self.assertEqual(report["requests"]["A"]["finished_ns"], 11_000_000_000)
