import torch


def route(x, cols):
    picked = x.gather(1, cols)
    accumulated = torch.zeros_like(x).scatter_add(1, cols, picked)
    return picked, accumulated


x = torch.tensor([[10.0, 20.0, 30.0], [4.0, 5.0, 6.0]], requires_grad=True)
picked, back = route(x, torch.tensor([[2, 2], [1, 0]]))
