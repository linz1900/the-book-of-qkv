import math
import torch


def momentum_trace(gradients, mu=0.8, damp=0.0, lr=0.1):
    w, v = 1.0, None
    states = []
    for g in gradients:
        v = g if v is None else mu * v + (1 - damp) * g
        w -= lr * v
        states.append((v, w))
    return states
