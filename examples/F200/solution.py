import torch
from torch.nn.functional import conv2d


def starts(length, kernel, stride, pad):
    if min(length, kernel, stride) <= 0 or pad < 0:
        raise ValueError("bad geometry")
    last = length + pad - kernel
    if last < -pad:
        raise ValueError("kernel too large")
    return list(range(-pad, last + 1, stride))
