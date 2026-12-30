import numpy as np


def output(x, w, a, b, alpha):
    r = a.shape[0]
    if r == 0 or b.shape[1] != r:
        raise ValueError("invalid rank")
    return x @ w.T + (alpha / r) * ((x @ a.T) @ b.T)
