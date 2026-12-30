import math
import torch


@torch.no_grad()
def tiled(q, k, v, rows=4, cols=128):
    if min(len(q), len(k), rows, cols) <= 0 or len(k) != len(v):
        raise ValueError(
            "nonempty tiles and matching key/value counts required"
        )
    scale = 1 / math.sqrt(q.shape[1])
    result, largest = [], 0
    for queries in q.split(rows):
        m = q.new_full((len(queries), 1), -torch.inf)
        denom = torch.zeros_like(m)
        acc = q.new_zeros((len(queries), v.shape[1]))
        for keys, values in zip(k.split(cols), v.split(cols)):
            scores = (queries @ keys.T) * scale
            largest = max(largest, scores.numel())
            new_m = torch.maximum(m, scores.amax(1, keepdim=True))
            factor = (m - new_m).exp()
            p = (scores - new_m).exp()
            denom = factor * denom + p.sum(1, keepdim=True)
            acc = factor * acc + p @ values
            m = new_m
        result.append(acc / denom)
    return torch.cat(result), largest
