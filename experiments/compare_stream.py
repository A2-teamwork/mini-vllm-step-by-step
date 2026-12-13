"""Record committed events and actual model calls for the B/A/C replay."""

from dataclasses import asdict

from experiments.compare_single import observe, record
from mini_vllm.scheduler import FinishedEvent, TokenEvent


def compare_stream(engine):
    prompts = {"B": "The first eight", "A": "The", "C": "The first"}
    refs = {}
    complete = engine.scheduler(2, num_blocks=5, block_size=2)
    for rid in ("B", "C"):
        ids, mask = engine.backend.encode(prompts[rid])
        refs[rid] = engine._generate_ids(ids, mask, 3)
        request = complete.submit(rid, prompts[rid], 3)
        assert request.prompt_ids == ids
        record(request=rid, prompt_ids=ids, reference=refs[rid].new_ids, stop=refs[rid].stop_reason)
    stream = complete.stream()
    first = next(stream)
    assert first == TokenEvent("B", 1, refs["B"].new_ids[0])
    assert complete.slots[0].status == "running" and len(complete.slots[0].new_ids) == 1
    observed = [first, *stream]
    for rid, ref in refs.items():
        expected = [TokenEvent(rid, i, t) for i, t in enumerate(ref.new_ids, 1)]
        assert [e for e in observed if e.request_id == rid] == expected + [FinishedEvent(rid, ref.stop_reason)]
    record(natural_events=[asdict(e) for e in observed])

    s = engine.scheduler(1, num_blocks=3, block_size=2)
    b, a, c = [s.submit(rid, prompt, 3) for rid, prompt in prompts.items()]
    with observe(engine.backend.model, "cancel_reuse") as calls:
        def step():
            previous = len(calls)
            event = s.step()
            assert len(calls) - previous == len(event.forwards)
            record(**asdict(event), tables=s.pages.pool.tables, free=len(s.pages.pool.free),
                   reserved=sum(s._budget(r) for r in s.slots if r is not None))
            return event

        initial = step()
        assert initial.events == [first] and initial.waiting == ["A", "C"] and initial.forwards == [["B"]]
        old = s.pages.pool.tables["B"]
        assert b.cache and calls[0]["ids"] == [b.prompt_ids]
        assert s.cancel("A") and s.cancel("B") and not s.cancel("B")
        cancelled = step()
        assert cancelled.events == [FinishedEvent("A", "cancelled"), FinishedEvent("B", "cancelled")]
        assert cancelled.forwards == [] and cancelled.released == {"B": 0}
        assert a.new_ids == [] and b.new_ids == [first.token_id] and b.cache is None
        assert s.slots == [None] and s.pages.lengths == {} and len(s.pages.pool.free) == 3
        reused = step()
        assert reused.admitted == {"C": 0} and reused.forwards == [["C"]]
        assert calls[1]["ids"] == [c.prompt_ids] and calls[1]["cached_length"] == 0
        assert s.pages.pool.tables["C"][0] in old
        c_events = list(reused.events)
        for _ in range(2):
            result = step()
            assert result.forwards == [["C"]]
            c_events.extend(result.events)
        assert c_events == [e for e in observed if e.request_id == "C"]
        assert (c.new_ids, c.stop_reason) == (refs["C"].new_ids, refs["C"].stop_reason)
        assert not s.cancel("C") and not s.cancel("B") and step().events == []
        assert len(calls) == 4 and len(s.pages.pool.free) == 3
