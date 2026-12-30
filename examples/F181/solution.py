import numpy as np


def phase(positions, omega, factor=1):
    if factor <= 0:
        raise ValueError("factor must be positive")
    return np.outer(positions, omega) / factor
