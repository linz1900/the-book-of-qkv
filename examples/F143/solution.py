from random import Random


def holdout(rows, count, seed):
    ids = sorted({prompt for prompt, _ in rows})
    if not 0 < count < len(ids):
        raise ValueError("need groups on both sides")
    reserved = set(Random(seed).sample(ids, count))
    train, valid = [], []
    for row in rows:
        (valid if row[0] in reserved else train).append(row)
    return train, valid
