import torch


def paired(a, b):
    if a.ndim != 3 or b.ndim != 3 or a.size(0) != b.size(0):
        raise ValueError("expected matching batches")
    if a.size(2) != b.size(1):
        raise ValueError("incompatible dot product")
    return torch.bmm(a, b)


a = torch.arange(24.0).reshape(2, 3, 4)
b = torch.arange(40.0).reshape(2, 4, 5)
y = paired(a, b)
