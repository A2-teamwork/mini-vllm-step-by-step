from .engine import Engine


def load_model(model_dir, *, backend=None, device=None, trust_local_tokenizer=False,
               max_model_len=None, weight_aliases=None):
    """Load a local checkpoint, or use an injected backend for offline tests."""
    if backend is None:
        from .transformers_backend import TransformersBackend

        backend = TransformersBackend(model_dir, device=device, trust_local_tokenizer=trust_local_tokenizer,
                                      weight_aliases=weight_aliases)
    elif weight_aliases:
        raise ValueError("weight_aliases requires a checkpoint, not an injected backend")
    return Engine(backend, max_model_len=max_model_len)
