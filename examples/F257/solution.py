import numpy as np


def scores(q, k, start):
    position = start + np.arange(len(k))
    return k @ q / np.sqrt(len(q)) + 0.5 * position


def paged(q, keys, values, table, length):
    width = keys.shape[1]
    if not 0 < length <= len(table) * width:
        raise ValueError("bad context length")
    peak, mass = -np.inf, 0.0
    total = np.zeros(values.shape[-1])
    for start in range(0, length, width):
        page = table[start // width]
        if not 0 <= page < len(keys):
            raise ValueError("bad page")
        used = min(width, length - start)
        s = scores(q, keys[page, :used], start)
        highest = max(peak, s.max())
        scale = np.exp(peak - highest)
        weights = np.exp(s - highest)
        mass = mass * scale + weights.sum()
        total = total * scale + weights @ values[page, :used]
        peak = highest
    return total / mass
