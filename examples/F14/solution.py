import torch


def swap_rows(x):
    return x.transpose(1, 2), x.permute(0, 2, 1)


x = torch.arange(24).reshape(2, 3, 4)
a, b = swap_rows(x)
