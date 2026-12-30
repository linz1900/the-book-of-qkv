import torch


def inspect(dtype):
    x = torch.tensor([1, 1 + 2**-10, 70000], dtype=torch.float32)
    y = x.to(dtype)
    return y.element_size(), torch.finfo(dtype).eps, y.float()
