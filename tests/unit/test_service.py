import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from http.client import HTTPConnection
from threading import Thread

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from experiments.replay_service import PROMPTS, post, replay
from mini_vllm import load_model
from mini_vllm.service import Service
from test_scheduler import HistoryBackend


def save_fixture(path):
    vocab = {"?": 0, "The": 1, "first": 2, "eight": 3}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="?"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?").save_pretrained(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        config = GPT2Config(n_layer=1, n_head=1, n_embd=8, n_positions=16,
                            vocab_size=4, eos_token_id=None, bos_token_id=None)
        GPT2LMHeadModel(config).save_pretrained(path)


class ServiceTests(unittest.TestCase):
    def test_cli_replay_matches_direct_commits(self):
        with tempfile.TemporaryDirectory() as model:
            save_fixture(model)
            engine = load_model(model, device="cpu", max_model_len=14)
            scheduler = engine.scheduler(2, num_blocks=5, block_size=2)
            for rid, prompt in PROMPTS.items():
                scheduler.submit(rid, prompt, 3)
            stream = scheduler.stream()
            expected = [asdict(next(stream))]
            for rid in ("A", "B"):
                self.assertTrue(scheduler.cancel(rid))
            expected.extend(asdict(e) for e in stream)
            self.assertEqual(len(scheduler.pages.pool.free), 5)
            with subprocess.Popen([sys.executable, "-B", "-m", "mini_vllm.service",
                                   "--model-dir", model, "--port", "0"],
                                  stdout=subprocess.PIPE, text=True) as proc:
                try:
                    port = json.loads(proc.stdout.readline())["port"]
                    client = subprocess.run([sys.executable, "-B", "-m", "experiments.replay_service",
                                             "--port", str(port)], capture_output=True, text=True, timeout=60)
                    self.assertEqual(client.returncode, 0, client.stderr)
                    self.assertEqual(json.loads(client.stdout), expected)
                finally:
                    proc.terminate()
                    proc.wait(timeout=15)

    def test_invalid_submit_leaves_service_usable(self):
        s = load_model(None, backend=HistoryBackend([])).scheduler(1)
        with Service(s) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                with self.assertRaises(ValueError):
                    post(connection, "/requests", {"request_id": "A", "prompt": "山", "max_new_tokens": -1})
                post(connection, "/requests", {"request_id": "A", "prompt": "山", "max_new_tokens": 0})
                self.assertEqual(post(connection, "/events/next", {})["event"], {"request_id": "A", "reason": "length"})
                self.assertIsNone(post(connection, "/events/next", {})["event"])
            finally:
                connection.close()
                server.shutdown()
                worker.join()
