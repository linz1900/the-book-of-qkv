import numpy as np


def probabilities(z, beta):
    centered = (z - z.max(axis=1, keepdims=True)) * beta
    weights = np.exp(centered)
    return weights / weights.sum(axis=1, keepdims=True)


def fit_temperature(z, y):
    lo, hi = 0.01, 10.0
    truth = z[np.arange(len(y)), y]
    gaps = z - truth[:, None]
    for _ in range(60):
        beta = (lo + hi) / 2
        gradient = (probabilities(z, beta) * gaps).sum(axis=1).mean()
        if gradient < 0:
            lo = beta
        else:
            hi = beta
    return 2 / (lo + hi)


def nll(z, y, temperature):
    scaled = z / temperature
    loss = np.logaddexp.reduce(scaled, axis=1) - scaled[np.arange(len(y)), y]
    return float(loss.mean())
