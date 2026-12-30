import torch


def scores(q, k):
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("expected four dimensions")
    if q.shape[:2] != k.shape[:2] or q.size(-1) != k.size(-1):
        raise ValueError("batch, heads and width must match")
    return torch.einsum("bhid,bhjd->bhij", q, k)


q = torch.arange(48.0).reshape(2, 3, 2, 4)
k = torch.arange(120.0).reshape(2, 3, 5, 4)
s = scores(q, k)
