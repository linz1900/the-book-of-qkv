"""E85 · 图文对齐 / Symmetric CLIP loss with simulated all-gather."""
import math
import torch
from torch.nn import functional as F


def symmetric_ce(scores):
    if scores.ndim != 2 or not scores.shape[0] or scores.shape[0] != scores.shape[1]:
        raise ValueError("expected a nonempty square matrix")
    labels = torch.arange(len(scores), device=scores.device)
    return (F.cross_entropy(scores, labels) +
            F.cross_entropy(scores.T, labels)) / 2


def clip_loss(shards, temperature=0.07, block=256):
    """shards contains matched (image, text) matrices in worker order.
    分块计算分母，所有工作进程的样本都参与竞争。
    Each row competes with all workers, even for unequal local batch sizes.
    """
    limits = torch.finfo(torch.float32)
    if (not shards or type(block) is not int or block < 1
            or type(temperature) not in (float, int)
            or not limits.tiny <= temperature <= limits.max):
        raise ValueError("require paired shards, positive temperature and block")
    dim = device = None
    for image, text in shards:
        if (image.ndim != 2 or image.shape != text.shape or not image.numel()
                or not image.is_floating_point() or not text.is_floating_point()
                or image.device != text.device
                or (dim is not None and (image.shape[1] != dim or image.device != device))):
            raise ValueError("paired, nonempty feature matrices required")
        dim, device = image.shape[1], image.device
    # torch.cat simulates differentiable all-gather in one process.
    def gather(index):
        x = torch.cat([s[index] for s in shards]).float()
        norm = x.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("invalid embedding")
        return x / norm

    a, b = gather(0), gather(1)
    n = len(a)
    total = a.new_zeros((), dtype=torch.float64)
    for i in range(0, n, block):
        end = min(n, i + block)
        labels = torch.arange(i, end, device=a.device)
        for q, k in ((a, b), (b, a)):
            scores = (q[i:end] @ k.T) / temperature
            # Sum in double to avoid overflow before normalization.
            total = total + F.cross_entropy(scores, labels, reduction="none").double().sum()
    return (total / (2 * n)).to(a.dtype)


if __name__ == "__main__":
    s = torch.tensor([[math.log(3.), 0.], [math.log(3.), 0.]])
    expected = (math.log(4/3) + math.log(4) + 2*math.log(2)) / 4
    assert abs(symmetric_ce(s).item() - expected) < 1e-6
    torch.manual_seed(42)
    a, b = [torch.randn(5, 7, requires_grad=True) for _ in range(2)]
    parts = [(a[:2], b[:2]), (a[2:], b[2:])]
    loss = clip_loss(parts, 0.5, block=2)
    ref = symmetric_ce(F.normalize(a) @ F.normalize(b).T / 0.5)
    torch.testing.assert_close(loss, ref)
    loss.backward()
    assert all(x.grad.norm(dim=1).gt(0).all() for x in (a, b))
    assert clip_loss([(a[:1], b[:1])]).item() == 0.
    try:
        clip_loss([(a, b[:3])])
    except ValueError:
        print("gather and labels checked")
    else:
        raise AssertionError("misaligned pairs accepted")
