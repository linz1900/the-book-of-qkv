import numpy as np


def selective(values, markers):
    h = 0.0
    states = []
    for u, m in zip(values, markers, strict=True):
        delta = np.logaddexp(0.0, m)  # softplus
        keep = np.exp(-delta)
        write = -np.expm1(-delta)  # stable 1 - exp(-delta)
        h = keep * h + write * u
        states.append(h)
    return np.array(states)
