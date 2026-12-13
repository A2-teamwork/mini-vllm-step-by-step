"""Play B, C, A through a running two-slot HTTP service."""

import argparse
import json
from http.client import HTTPConnection


PROMPTS = {"B": "The first eight", "C": "The first", "A": "The"}


def post(connection, path, body):
    connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    data = json.loads(response.read())
    if response.status != 200:
        raise ValueError(data)
    return data


def replay(port, prefix="", metrics=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    events = []
    try:
        for rid, prompt in PROMPTS.items():
            key = prefix + rid
            ack = post(connection, "/requests", {"request_id": key, "prompt": prompt, "max_new_tokens": 3})
            assert ack["request_id"] == key
            if metrics is not None:
                metrics.receive(key, ack["received_ns"])
        while True:
            event = post(connection, "/events/next", {})["event"]
            if event is None:
                break
            if metrics is not None:
                metrics.deliver(event)
            events.append(event)
            if len(events) == 1:
                assert event["request_id"] == prefix + "B" and event["index"] == 1
                for rid in ("A", "B"):
                    reply = post(connection, "/cancel", {"request_id": prefix + rid})
                    assert reply["accepted"]
    finally:
        connection.close()
    for rid, reason, count in (("A", "cancelled", 0), ("B", "cancelled", 1), ("C", "length", 3)):
        owned = [e for e in events if e["request_id"] == prefix + rid]
        assert owned[-1] == {"request_id": prefix + rid, "reason": reason}
        assert [e["index"] for e in owned[:-1]] == list(range(1, count + 1))
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(json.dumps(replay(args.port)))
