import numpy as np


def recurrent(x, a, b, c, h=0.0):
    ys = []
    for u in x:
        h = a * h + b * u
        ys.append(c * h)
    return np.array(ys)


def convolution(x, a, b, c, h=0.0):
    t = np.arange(len(x))
    if len(t) == 0:
        return np.array([])
    kernel = c * b * np.power(a, t)
    forced = np.convolve(x, kernel, mode="full")[: len(x)]
    return forced + c * h * np.power(a, t + 1)
