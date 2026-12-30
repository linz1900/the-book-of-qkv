import math
import torch


def bidirectional(tokens, positions=None):
    x = tokens if positions is None else tokens + positions
    scores = (x @ x.T) / math.sqrt(x.shape[-1])
    return scores.softmax(-1) @ x
