from collections import Counter


def dispatch(preferences, capacity, retry):
    if min(capacity) < 0:
        raise ValueError("negative capacity")
    used = [0] * len(capacity)
    chosen, rejected, counts = [], [], Counter()
    for token, ranked in enumerate(preferences):
        for rank, e in enumerate(ranked[: 2 if retry else 1]):
            if used[e] >= capacity[e]:
                rejected.append((token, e))
                continue
            used[e] += 1
            chosen.append(e)
            counts["fallback" if rank else "first"] += 1
            break
        else:
            counts["dropped"] += 1
            chosen.append(None)
    return chosen, used, rejected, counts
