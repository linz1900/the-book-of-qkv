import torch


def loss(w):
    return w.square() + 3 * w


w = torch.tensor(2.0, requires_grad=True)
