import numpy as np


def curve(x, y, train, valid, degree, steps=300):
    features = np.polynomial.chebyshev.chebvander(x, degree)
    w = np.zeros(degree + 1)
    history = []
    for step in range(steps + 1):
        error = features @ w - y
        history.append(
            [np.mean(error[train] ** 2), np.mean(error[valid] ** 2)]
        )
        if step < steps:
            grad = features[train].T @ error[train] / len(train)
            w -= 0.12 * grad
    return np.array(history)
