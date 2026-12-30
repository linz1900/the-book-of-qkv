import torch


def pick_or_fill(x, keep):
    return x[keep], x.masked_fill(~keep, 0)


x = torch.arange(6).reshape(2, 3)
keep = x % 2 == 0
packed, full = pick_or_fill(x, keep)
