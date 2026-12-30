import numpy as np


def quantize(x, scale=None):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("expected finite weights")
    if scale is None:
        peak = np.abs(x).max()
        scale = peak / 127 if peak else 1.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid scale")
    q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
    return q, scale, q.astype(np.float64) * scale
