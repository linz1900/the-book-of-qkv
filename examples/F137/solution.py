import numpy as np

nf4 = np.array(
    [
        -1.0,
        -0.6961928,
        -0.5250731,
        -0.3949175,
        -0.2844414,
        -0.1847734,
        -0.0910500,
        0.0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.3379152,
        0.4407098,
        0.5626170,
        0.7229568,
        1.0,
    ]
)
uniform = np.arange(-7, 8) / 7


def nearest(values, table):
    x = np.asarray(values, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite weights")
    scale = float(np.abs(x).max()) or 1.0
    distance = np.abs(x[..., None] / scale - table)
    ids = distance.argmin(axis=-1)
    reconstructed = table[ids] * scale
    error = np.mean((reconstructed - x) ** 2)
    return ids, reconstructed, error
