import numpy as np


def paired(a, b, draws=5000, seed=14):
    if not a or a.keys() != b.keys() or draws < 1:
        raise ValueError("unaligned questions or invalid draw count")
    gaps = []
    for q in sorted(a):
        if not a[q] or a[q].keys() != b[q].keys():
            raise ValueError("unaligned variants")
        gaps.append(np.mean([b[q][v] - a[q][v] for v in sorted(a[q])]))
    x = 100 * np.asarray(gaps)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite difference")
    if np.ptp(x) == 0:
        return float(x[0]), None
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(draws)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), (float(lo), float(hi))
