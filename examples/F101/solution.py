def commit(cached, prefix, proposed):
    # One unpadded sequence. Each item is (absolute position, token).
    full = list(enumerate(prefix))
    if full[: len(cached)] != cached:
        raise ValueError("stale prefix")
    expected = full[len(cached) :]
    if not expected or proposed != expected:
        raise ValueError(f"expected {expected}, received {proposed}")
    return cached + proposed
