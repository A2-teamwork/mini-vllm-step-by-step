import torch
import transformers

from .cache_rows import merge_cache_rows, split_cache_rows
from .paged_attention import forward_paged
from .weights import load_weights


class TransformersBackend:
    forward_paged = forward_paged
    merge_cache_rows = staticmethod(merge_cache_rows)
    split_cache_rows = staticmethod(split_cache_rows)

    def __init__(self, model_dir, *, device=None, trust_local_tokenizer=False, weight_aliases=None):
        options = {"local_files_only": True}
        config = transformers.AutoConfig.from_pretrained(model_dir, **options)
        self.max_model_len = config.get_text_config().max_position_embeddings
        if type(self.max_model_len) is not int or self.max_model_len < 1:
            raise ValueError("expected a positive max_position_embeddings in the text config")
        model_class = getattr(transformers, config.architectures[0])
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=trust_local_tokenizer, **options
        )
        self.model = load_weights(model_class, model_dir, config, device, weight_aliases)
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.pad_token_id = self.tokenizer.pad_token_id

    def encode(self, prompt):
        encoded = self.tokenizer(prompt, return_attention_mask=True)
        return encoded.input_ids, encoded.attention_mask

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask):
        device = self.model.device
        return self.model(
            input_ids=torch.tensor(input_ids, device=device),
            attention_mask=torch.tensor(attention_mask, device=device),
            use_cache=False,
        ).logits

    def decode(self, new_ids):
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)

    @torch.inference_mode()
    def forward_cached(self, input_ids, attention_mask, position_ids, cache):
        device = self.model.device
        output = self.model(
            input_ids=torch.tensor(input_ids, device=device),
            attention_mask=torch.tensor(attention_mask, device=device),
            position_ids=torch.tensor(position_ids, device=device),
            past_key_values=cache,
            use_cache=True,
        )
        return output.logits, output.past_key_values
