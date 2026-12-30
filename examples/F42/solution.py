import torch
import torch.nn.functional as F


def kl(p, q):
    if p.ndim != 2 or p.shape != q.shape or not p.numel():
        raise ValueError("expected matching nonempty [batch, classes]")
    for a in (p, q):
        if not (a > 0).all() or not torch.allclose(
            a.sum(1), a.new_ones(a.size(0))
        ):
            raise ValueError("expected positive normalized rows")
    return F.kl_div(q.log(), p, reduction="batchmean")
