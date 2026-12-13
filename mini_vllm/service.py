"""Single-consumer loopback HTTP interface to the synchronous scheduler."""

import argparse
import json
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic_ns

from . import load_model


class Service(HTTPServer):
    def __init__(self, scheduler, port=0):
        self.scheduler = scheduler
        self.pending = deque()
        super().__init__(("127.0.0.1", port), Handler)

    def next_event(self):
        if not self.pending:
            self.pending.extend(self.scheduler.step().events)
        return asdict(self.pending.popleft()) if self.pending else None


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1048576:
                raise ValueError("expected a JSON object of up to 1 MiB")
            body = json.loads(self.rfile.read(length))
            received_ns = monotonic_ns()
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            if self.path == "/requests":
                if not isinstance(body.get("prompt"), str):
                    raise ValueError("expected a text prompt")
                request = self.server.scheduler.submit(
                    body["request_id"], body["prompt"], body["max_new_tokens"])
                response = {"request_id": request.request_id, "received_ns": received_ns}
            elif self.path == "/cancel":
                rid = body["request_id"]
                if not isinstance(rid, str):
                    raise ValueError("expected a string request_id")
                response = {"accepted": self.server.scheduler.cancel(rid)}
            elif self.path == "/events/next":
                response = {"event": self.server.next_event()}
            else:
                self.reply(404, {"error": "unknown endpoint"})
                return
        except (KeyError, ValueError) as error:
            self.reply(400, {"error": str(error)})
            return
        self.reply(200, response)

    def reply(self, code, response):
        data = json.dumps(response).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument("--num-blocks", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=14)
    args = parser.parse_args()
    engine = load_model(args.model_dir, device=args.device, max_model_len=args.max_model_len)
    scheduler = engine.scheduler(args.capacity, num_blocks=args.num_blocks, block_size=args.block_size)
    with Service(scheduler, args.port) as server:
        print(json.dumps({"port": server.server_port}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
