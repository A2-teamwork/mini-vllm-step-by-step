"""Measure a fixed, single-consumer HTTP workload against the loaded model."""

from dataclasses import asdict, dataclass
from threading import Thread
from time import monotonic_ns

import torch

from experiments.compare_single import record
from experiments.replay_service import replay
from mini_vllm.service import Service


@dataclass
class Timing:
    received_ns: int
    first_ns: int | None = None
    finished_ns: int | None = None
    tokens: int = 0


class Metrics:
    def __init__(self, clock=monotonic_ns):
        self.clock = clock
        self.requests = {}

    def receive(self, rid, received_ns):
        self.requests[rid] = Timing(received_ns)

    def deliver(self, event):
        now = self.clock()
        timing = self.requests[event["request_id"]]
        if "token_id" in event:
            if timing.first_ns is None:
                timing.first_ns = now
            timing.tokens += 1
        else:
            timing.finished_ns = now

    def report(self):
        timings = self.requests.values()
        start = min(t.received_ns for t in timings)
        end = max(t.finished_ns for t in timings)
        count = sum(t.tokens for t in timings)
        return dict(requests={rid: asdict(t) for rid, t in self.requests.items()},
                    ttft_ms={rid: (t.first_ns - t.received_ns) / 1e6 if t.first_ns is not None else None
                             for rid, t in self.requests.items()},
                    start_ns=start, end_ns=end, tokens=count,
                    tokens_per_second=count * 1e9 / (end - start))


def benchmark(engine):
    s = engine.scheduler(2, num_blocks=5, block_size=2)
    with Service(s) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            for iteration in range(4):
                prefix = f"{iteration}-"
                metrics = Metrics()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                events = replay(server.server_port, prefix, metrics)
                torch.cuda.synchronize()
                ids = [event["token_id"] for event in events if "token_id" in event]
                assert ids == [3665, 3065, 567, 1144], events
                assert s.slots == [None, None] and len(s.pages.pool.free) == 5
                record(service_round=iteration, warmup=iteration == 0, events=events,
                       allocated_bytes=torch.cuda.max_memory_allocated(),
                       reserved_bytes=torch.cuda.max_memory_reserved(), **metrics.report())
        finally:
            server.shutdown()
            worker.join()
