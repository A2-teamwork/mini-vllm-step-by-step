def next_token_logits(backend, prefix, mask):
    """Run one unpadded full prefix and return the last position's scores."""
    return last_position(backend.forward([prefix], [mask]), len(prefix))


def last_position(logits, query_length):
    return last_positions(logits, 1, query_length)[0]


def last_positions(logits, batch_size, query_length):
    """Left padding aligns every live row's final query with the last column."""
    shape = tuple(logits.shape)
    if len(shape) != 3 or shape[:2] != (batch_size, query_length) or shape[2] == 0:
        raise ValueError(f"expected logits [{batch_size}, {query_length}, vocab>0], got {shape}")
    return logits[:, -1]
