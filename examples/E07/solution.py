"""先保证质量，再按比例组包。Filter first, then draw complete source bundles."""
from __future__ import annotations
from collections import Counter
from math import gcd, isfinite
from random import Random
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")


def lexical_counts(text: str) -> tuple[int,int]:
    """空格分词示例。Replace whitespace splitting for languages without word spaces."""
    words = text.casefold().split()
    return len(set(words)), len(words)


def lexical_score(text: str) -> float:
    """Too few tokens give no score. NaN is rejected even at threshold zero."""
    unique, total = lexical_counts(text)
    return unique / total if total >= 4 else float("nan")


def describe(text: str, threshold: float):
    unique, total = lexical_counts(text)
    return unique, total, lexical_score(text) >= threshold


def select(sources: dict[str, Iterable[T]], weights: dict[str, int],
           score: Callable[[T], float], threshold: float, seed: int = 0):
    """A finite window, without replacement. Weights define the target ratio.
    候选不足时宁可少发，绝不为凑数放松阈值。剩余合格样本可留到下一窗。
    """
    if not sources or set(weights) != set(sources):
        raise ValueError("supply one weight per source")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    if any(type(w) is not int or w < 0 for w in weights.values()):
        raise ValueError("expected nonnegative integer weights")
    divisor = gcd(*weights.values())
    if divisor == 0:
        raise ValueError("at least one source must be active")
    quota = {k: w // divisor for k,w in weights.items()}
    pools, audit = {}, {}
    rng = Random(seed)
    for name in sorted(sources):
        stats = audit[name] = Counter()
        pool = pools[name] = []
        for value in sources[name]:
            stats["seen"] += 1
            grade = float(score(value))
            if not isfinite(grade) or not 0 <= grade <= 1:
                stats["invalid"] += 1
            elif grade < threshold:
                stats["low"] += 1
            else:
                pool.append(value)
        rng.shuffle(pool)
    # The scarcest source determines how many whole bundles fit.
    n = min(len(pools[k]) // w for k,w in quota.items() if w)
    chosen = []
    for _ in range(n):
        bundle = [(k, pools[k].pop()) for k in sorted(quota) for _ in range(quota[k])]
        rng.shuffle(bundle)
        chosen.extend(bundle)
    for k, stats in audit.items():
        stats.update(selected=n*quota[k], surplus=len(pools[k]))
    return chosen, pools, audit


if __name__ == "__main__":
    boundary = "red red blue blue green"
    assert describe(boundary,.6) == (3,5,True)
    assert describe("",0) == (0,0,False)
    assert describe("x",.6) == (1,1,False)
    assert describe("a a b b",.6) == (2,4,False)
    sources = {"web": [f"a b c {i}" for i in range(8)] + ["x"],
               "video": [boundary, "a b c d", "a a a a"]}
    chosen, spare, stats = select(sources, {"web":2, "video":2}, lexical_score, .6)
    assert Counter(name for name,_ in chosen) == {"web":2, "video":2}
    assert ("video",boundary) in chosen and len(spare["web"]) == 6
    assert stats["web"]["invalid"] == stats["video"]["low"] == 1
    out, _, log = select({"a":[.6, .7], "b":[float("nan"),.4]},
                         {"a":2,"b":1}, float, .6)
    assert not out and log["b"]["invalid"] == 1
    chosen, _, _ = select(sources, {"web":2, "video":1}, lexical_score, .6)
    for start in range(0, len(chosen), 3):
        assert Counter(k for k,_ in chosen[start:start+3]) == {"web":2, "video":1}
    print(stats)
