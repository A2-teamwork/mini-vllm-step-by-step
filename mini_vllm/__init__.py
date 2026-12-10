from .engine import Engine


def load_model(model_dir, *, backend=None, device=None, trust_local_tokenizer=False,
               max_model_len=None):
    """Load a local checkpoint, or use an injected backend for offline tests."""
    if backend is None:
        from .transformers_backend import TransformersBackend

        backend = TransformersBackend(model_dir, device=device, trust_local_tokenizer=trust_local_tokenizer)
    return Engine(backend, max_model_len=max_model_len)
