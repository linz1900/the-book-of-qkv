# Each rule refers to IDs already defined in the vocabulary.
RULES = [(ord("l"), ord("o")), (256, ord("w"))]
VOCAB = [bytes([i]) for i in range(256)]
for left, right in RULES:
    VOCAB.append(VOCAB[left] + VOCAB[right])


def encode(text):
    ids = list(text.encode("utf-8"))
    for new_id, pair in enumerate(RULES, start=256):
        out = []
        i = 0
        while i < len(ids):
            if tuple(ids[i : i + 2]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def decode(ids):
    if any(i < 0 or i >= len(VOCAB) for i in ids):
        raise ValueError("unknown ID")
    return b"".join(VOCAB[i] for i in ids).decode("utf-8")
