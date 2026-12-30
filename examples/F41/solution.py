import torch
import torch.nn.functional as F


def smooth(z, label, eps):
    if not 0 <= eps <= 1:
        raise ValueError("smoothing outside [0, 1]")
    q = torch.full_like(z, eps / z.numel())
    q[label] += 1 - eps
    loss = -(q * z.log_softmax(0)).sum()
    return q, loss
