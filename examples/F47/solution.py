import math
import torch


def constant_steps(g, steps, b1=0.9, b2=0.999, eps=1e-8):
    m = v = 0.0
    for t in range(1, steps + 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        raw = m / (math.sqrt(v) + eps)
        fixed = (m / (1 - b1**t)) / (math.sqrt(v / (1 - b2**t)) + eps)
        yield raw, fixed
