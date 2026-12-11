import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from mini_vllm import load_model


class WeightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        config = GPT2Config(n_embd=4, n_head=1, n_layer=1, n_positions=8,
                            vocab_size=6, tie_word_embeddings=False, eos_token_id=5, bos_token_id=0)
        config.architectures = ["GPT2LMHeadModel"]
        config.save_pretrained(self.path)
        vocab = {word: i for i, word in enumerate(["?", "山", "水", "清", ".", "<end>"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="?"))
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?", eos_token="<end>").save_pretrained(self.path)
        self.state = GPT2LMHeadModel(config).state_dict()
        self.expected = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        del self.state["lm_head.weight"]
        self.state["output.weight"] = self.expected

    def load(self):
        save_file(self.state, self.path / "model.safetensors")
        return load_model(self.path, weight_aliases={"output.weight": "lm_head.weight"})

    def test_exact_alias_loads_tensor(self):
        model = self.load().backend.model
        torch.testing.assert_close(model.lm_head.weight, self.expected, atol=0, rtol=0)
        torch.testing.assert_close(model.transformer.wte.weight, self.state["transformer.wte.weight"])

    def test_missing_parameter(self):
        del self.state["transformer.ln_f.bias"]
        with self.assertRaisesRegex(ValueError, r"missing_keys.*transformer\.ln_f\.bias"):
            self.load()

    def test_unexpected_parameter(self):
        self.state["extra.weight"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, r"unexpected_keys.*extra\.weight"):
            self.load()

    def test_mismatched_shape(self):
        self.state["output.weight"] = self.expected[:5].contiguous()
        with self.assertRaisesRegex(ValueError, r"mismatched_keys.*lm_head\.weight") as error:
            self.load()
        self.assertIn("5, 4", str(error.exception))
        self.assertIn("6, 4", str(error.exception))

    def test_alias_collision(self):
        self.state["lm_head.weight"] = self.expected.clone()
        with self.assertRaisesRegex(ValueError, r"both map to lm_head\.weight"):
            self.load()
