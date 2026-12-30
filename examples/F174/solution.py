from math import comb
from statistics import mean


def pass_at_k(outcomes, k):
    if not outcomes or type(k) is not int or k < 1:
        raise ValueError("need prompts and a positive integer k")
    values = []
    for flags in outcomes.values():
        n = len(flags)
        if n < k or any(x not in (0, 1) for x in flags):
            raise ValueError("insufficient or invalid outcomes")
        c = sum(flags)
        values.append(1 - comb(n - c, k) / comb(n, k))
    return mean(values)


def compare(a, b, budget, ks):
    if a.keys() != b.keys() or any(
        len(flags) != budget for batch in (a, b) for flags in batch.values()
    ):
        raise ValueError("match prompts and sample budgets")
    return {k: (pass_at_k(a, k), pass_at_k(b, k)) for k in ks}
