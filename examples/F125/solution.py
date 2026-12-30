import numpy as np


def compose(x, a, b):
    hidden = x @ a.T
    update = b @ a
    return hidden @ b.T, x @ update.T, update
