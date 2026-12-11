def next_token_logits(backend, prefix, mask):
    """Run one unpadded full prefix and return the last position's scores."""
    logits = backend.forward([prefix], [mask])
    shape = tuple(logits.shape)
    if len(shape) != 3 or shape[:2] != (1, len(prefix)) or shape[2] == 0:
        raise ValueError(f"expected logits [1, {len(prefix)}, vocab>0], got {shape}")
    return logits[0, -1]
