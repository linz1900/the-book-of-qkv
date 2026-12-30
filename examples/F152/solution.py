from random import Random
from collections import Counter


def evaluate(rows, judge, seed, swap=False):
    rng = Random(seed)
    counts = Counter(win=0, tie=0, loss=0)
    if not rows:
        raise ValueError("no held-out prompts")
    for prompt, old, new in rows:
        new_side = rng.randrange(2) ^ int(swap)
        shown = (new, old) if new_side == 0 else (old, new)
        vote = judge(prompt, *shown)
        if vote not in (0, 1, None):
            raise ValueError("invalid verdict")
        label = (
            "tie" if vote is None else ("win" if vote == new_side else "loss")
        )
        counts[label] += 1
    decisive = counts["win"] + counts["loss"]
    return (
        dict(counts),
        counts["win"] / len(rows),
        counts["win"] / decisive if decisive else None,
    )
