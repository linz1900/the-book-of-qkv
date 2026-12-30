"""E86 · 逐对图文损失 / Stable SigLIP-style pairwise loss."""
import math
import torch
from torch.nn import functional as F


def pair_loss(scores, positive=None):
    if scores.ndim != 2 or not scores.numel() or not scores.is_floating_point():
        raise ValueError("empty or invalid matrix")
    n, m = scores.shape
    if positive is None:
        if n != m:
            raise ValueError("rectangular input requires a match matrix")
        positive = torch.eye(n, device=scores.device, dtype=torch.bool)
    if (positive.shape != scores.shape or positive.dtype != torch.bool
            or positive.device != scores.device):
        raise ValueError("expected a boolean match matrix")
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    signed = torch.where(positive, scores, -scores)
    # 每图汇总所有配对。Sum over pairs, then average over images.
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite scores")
    result = (F.softplus(-signed) / n).sum()
    if not torch.isfinite(result):
        raise ValueError("pair loss overflow")
    return result


def siglip(images, text, scale=1., bias=0., positive=None):
    if (images.ndim != 2 or text.ndim != 2 or images.device != text.device or
            not images.is_floating_point() or not text.is_floating_point() or
            images.size(1) != text.size(1) or not images.size(1)):
        raise ValueError("feature dimensions must match")
    if (not 0 < scale <= torch.finfo(torch.float32).max or
            not abs(bias) <= torch.finfo(torch.float32).max or
            torch.tensor(scale,dtype=torch.float32).item()==0 or
            not all(torch.linalg.vector_norm(v.float(),dim=-1).isfinite().all()
                    for v in (images,text))):
        raise ValueError("invalid scale or bias")
    a = F.normalize(images.float(), dim=-1)
    b = F.normalize(text.float(), dim=-1)
    return pair_loss(scale * (a @ b.T) + bias, positive)


if __name__ == "__main__":
    a = math.log(3)
    x = torch.eye(2, requires_grad=True)
    loss = siglip(x, x, scale=2*a, bias=-a)
    assert abs(loss.item() - 2*math.log(4/3)) < 1e-6
    loss.backward()
    assert torch.isfinite(x.grad).all()
    s = torch.tensor([[a]])
    assert abs(pair_loss(s).item()-math.log(4/3)) < 1e-6
    assert abs(pair_loss(s, torch.tensor([[False]])).item()-math.log(4)) < 1e-6
    assert pair_loss(torch.tensor([[-1000.]])).item() == 1000
    try:
        siglip(x, x[:1])
    except ValueError:
        print(round(loss.item(), 6))
    else:
        raise AssertionError("unpaired input accepted")
