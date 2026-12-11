def next_token_logits(backend, prefix, mask):
    """Run one unpadded full prefix and return the last position's scores."""
    return last_position(backend.forward([prefix], [mask]), len(prefix))


def last_position(logits, query_length):
    shape = tuple(logits.shape)
    if len(shape) != 3 or shape[:2] != (1, query_length) or shape[2] == 0:
        raise ValueError(f"expected logits [1, {query_length}, vocab>0], got {shape}")
    return logits[0, -1]
