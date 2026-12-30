from random import Random
from statistics import mean


def sample_value(n, p_correct, seed):
    if n <= 0 or not 0 <= p_correct <= 1:
        raise ValueError("invalid sample count or probability")
    rng = Random(seed)
    prefix = "2+2="
    draws = []
    for _ in range(n):
        suffix = "4" if rng.random() < p_correct else "5"
        draws.append((prefix + suffix, 4 * int(suffix == "4")))
    return draws, mean(g for _, g in draws)
