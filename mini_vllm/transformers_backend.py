import torch
import transformers


class TransformersBackend:
    def __init__(self, model_dir, *, device=None, trust_local_tokenizer=False):
        options = {"local_files_only": True}
        config = transformers.AutoConfig.from_pretrained(model_dir, **options)
        self.max_model_len = config.get_text_config().max_position_embeddings
        if type(self.max_model_len) is not int or self.max_model_len < 1:
            raise ValueError("expected a positive max_position_embeddings in the text config")
        model_class = getattr(transformers, config.architectures[0])
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=trust_local_tokenizer, **options
        )
        placement = {} if device is None else {"device_map": {"": device}}
        self.model = model_class.from_pretrained(
            model_dir, config=config, dtype="auto", **placement, **options
        )
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])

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
