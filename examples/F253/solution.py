import torch
import torch.nn.functional as F


def output_shards(x, weight, bias):
    if weight.shape[0] < 2 or bias.shape != (weight.shape[0],):
        raise ValueError("two nonempty parts with matching bias required")
    ws, bs = weight.chunk(2, dim=0), bias.chunk(2)
    return [F.linear(x, w, b) for w, b in zip(ws, bs)]


def next_layer(parts, weight, bias):
    widths = [p.shape[-1] for p in parts]
    cols = weight.split(widths, dim=1)
    return sum(F.linear(x, w) for x, w in zip(parts, cols)) + bias
