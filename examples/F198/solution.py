from statistics import median
from time import perf_counter_ns
import torch
from torch import nn


def make_attention():
    layer = nn.MultiheadAttention(2, 1, bias=False, batch_first=True)
    with torch.no_grad():
        # Q=K=0 gives uniform attention. V maps [signal, score] to [0, signal].
        layer.in_proj_weight.zero_()
        layer.in_proj_weight[5, 0] = 1
        layer.out_proj.weight.copy_(torch.eye(2))
    return layer.eval()


def step(layer, h):
    return h + layer(h, h, h, need_weights=False)[0]


@torch.inference_mode()
def classify(layer, h, threshold=None, limit=4):
    if limit < 1:
        raise ValueError("positive depth required")
    if threshold is None:
        for _ in range(limit):
            h = step(layer, h)
        return h[:, 0, 1] > 0, torch.full((len(h),), limit)
    active = torch.arange(len(h))
    pred = torch.empty(len(h), dtype=torch.bool)
    depth = torch.empty(len(h), dtype=torch.long)
    for r in range(1, limit + 1):
        h = step(layer, h)
        score = h[:, 0, 1]
        done = (score.abs() >= threshold) | (r == limit)
        ids = active[done]
        pred[ids], depth[ids] = score[done] > 0, r
        active, h = active[~done], h[~done]
        if len(active) == 0:
            break
    return pred, depth


def benchmark(layer, h, target, threshold):
    classify(layer, h, threshold)
    times = []
    for _ in range(15):
        start = perf_counter_ns()
        pred, depths = classify(layer, h, threshold)
        times.append((perf_counter_ns() - start) / 1e6)
    return (
        (pred == target).float().mean().item(),
        depths.tolist(),
        median(times),
    )
