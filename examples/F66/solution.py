PAD, BOS, EOS = 0, 1, 2


def pack(content, limit):
    if limit < 2:
        raise ValueError("need room for BOS and EOS")
    if any(i <= EOS for i in content):
        raise ValueError("expected raw content IDs >= 3")
    real = [BOS, *content[: limit - 2], EOS]
    n = len(real)
    return real + [PAD] * (limit - n), [i < n for i in range(limit)]
