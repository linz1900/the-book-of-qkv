import numpy as np


def paired(seed, penalty=0.2):
    data, split, init = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(data)
    x = rng.normal(size=(200, 12))
    y = x[:, 0] - 0.5 * x[:, 1] + rng.normal(size=len(x)) > 0
    ids = np.random.default_rng(split).permutation(len(x))
    tr, va = ids[:40], ids[40:]
    w0 = np.random.default_rng(init).normal(scale=0.05, size=x.shape[1])

    def run(lam):
        w = w0.copy()
        for _ in range(100):
            p = 1 / (1 + np.exp(-x[tr] @ w))
            grad = x[tr].T @ (p - y[tr]) / len(tr)
            w -= 0.2 * (grad + lam * w)
        return np.mean((x[va] @ w >= 0) == y[va])

    a, b = run(0.0), run(penalty)
    return seed, a, b, b - a
