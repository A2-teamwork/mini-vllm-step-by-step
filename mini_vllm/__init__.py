from .engine import Engine


def load_model(model_dir, *, backend=None):
    """Load a local checkpoint, or use an injected backend for offline tests."""
    if backend is None:
        from .transformers_backend import TransformersBackend

        backend = TransformersBackend(model_dir)
    return Engine(backend)
