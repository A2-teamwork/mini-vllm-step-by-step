"""Replay the capacity-two A/B/C timeline against cached single requests."""

from dataclasses import asdict

from experiments.compare_single import observe, record


def compare_schedule(engine):
    specs = {"A": ("The first eight prime numbers are", 6),
             "B": ("The first eight", 2), "C": ("The first", 2)}
    scheduler = engine.scheduler(2)
    requests, references = {}, {}
    for rid, (prompt, limit) in specs.items():
        ids, mask = engine.backend.encode(prompt)
        references[rid] = engine._generate_ids(ids, mask, limit)
        record(request=rid, prompt_ids=ids, single=references[rid].new_ids,
               stop=references[rid].stop_reason)
    expected_groups = [
        [["A"]], [["B"], ["A"]], [["A", "B"]], [["C"], ["A"]], [["A", "C"]], [["A"]],
    ]
    expected_releases = [{}, {}, {"B": 1}, {}, {"C": 1}, {"A": 0}]
    for step, groups in enumerate(expected_groups):
        if step < 3:
            rid = "ABC"[step]
            requests[rid] = scheduler.submit(rid, *specs[rid])
        prefixes = {rid: r.prompt_ids + r.new_ids for rid, r in requests.items()}
        with observe(engine.backend.model, f"schedule_{step + 1}") as calls:
            event = scheduler.step()
        record(step=step + 1, **asdict(event))
        assert event.forwards == groups and len(calls) == len(groups), event
        assert event.released == expected_releases[step], event
        assert event.waiting == (["C"] if step == 2 else []), event
        for group, call in zip(groups, calls):
            assert len(call["ids"]) == len(group), call
            for row, rid in enumerate(group):
                prefix = prefixes[rid]
                index = len(prefix) - len(requests[rid].prompt_ids)
                expected = references[rid].new_ids[index]
                actual = event.tokens[rid]
                if expected != actual:
                    raise AssertionError(dict(request=rid, step=step + 1, prefix=prefix,
                                              single_token=expected, scheduled_token=actual))
                assert call["ids"][row] == (prefix if index == 0 else prefix[-1:]), call
                assert call["positions"][row] == (list(range(len(prefix))) if index == 0
                                                   else [len(prefix) - 1]), call
                bits = call["mask"][row]
                assert bits == [0] * (len(bits) - len(prefix)) + [1] * len(prefix), call
                assert (call["cache_type"] is None) == (index == 0), call
    for rid, r in requests.items():
        ref = references[rid]
        assert (r.new_ids, r.stop_reason, r.status, r.cache) == (ref.new_ids, ref.stop_reason, "finished", None)
        record(request=rid, scheduled=r.new_ids, stop=r.stop_reason)
