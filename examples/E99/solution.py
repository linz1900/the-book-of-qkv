"""E99 · 可训练查询 / Minimal Q-Former with learned query tokens."""
import math
import torch
from torch import nn


class QueryReader(nn.Module):
    """One cross-attention round with independent key and value projections."""
    def __init__(self, patches_dim, width, count):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (patches_dim, width, count)):
            raise ValueError("positive dimensions required")
        self.query = nn.Parameter(torch.randn(count, width)/math.sqrt(width))
        self.key = nn.Linear(patches_dim, width, bias=False)
        self.value = nn.Linear(patches_dim, width, bias=False)

    def forward(self, patches, valid):
        if patches.ndim != 3 or patches.size(-1) != self.key.in_features:
            raise ValueError("expected [B,P,patches_dim]")
        if valid.device != patches.device or valid.dtype != torch.bool or valid.shape != patches.shape[:2]:
            raise ValueError("expected boolean [B,P] on the patch device")
        if not valid.any(dim=1).all():
            raise ValueError("need one visible patch per image")
        x = patches.masked_fill(~valid[..., None], 0.)
        keys, values = self.key(x), self.value(x)
        # 所有样本共用可学习的查询。Queries are shared across examples.
        # Accumulate in at least FP32 before scaling, including under autocast.
        work = torch.float64 if keys.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=keys.device.type, enabled=False):
            scores = self.query.to(work) @ keys.to(work).transpose(-1, -2)
            scores = scores / math.sqrt(self.query.size(1))
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        weights = scores.softmax(dim=-1)
        return weights.to(values.dtype) @ values, weights


if __name__ == "__main__":
    m = QueryReader(1, 1, 2)
    with torch.no_grad():
        m.query[:, 0] = torch.tensor([1., -1.])
        m.key.weight.fill_(1.)
        m.value.weight.fill_(1.)
    x = torch.tensor([[[0.], [2.], [999.]], [[7.], [7.], [7.]]])
    keep = torch.tensor([[True, True, False], [True, True, True]])
    y, w = m(x, keep)
    assert y.shape == (2, 2, 1) and (w[0, :, 2] == 0).all()
    torch.testing.assert_close(y[1], torch.full_like(y[1], 7.))
    assert abs(y[0].sum().item()-2.) < 1e-6
    y[0, 0, 0].backward()
    # d(2 sigmoid(2q))/dq at q=1.
    grad = m.query.grad[0, 0].item()
    assert abs(grad-0.41997434) < 1e-5
    assert m.query.grad[1, 0] == 0
    try:
        m(x, torch.zeros_like(keep))
    except ValueError:
        print("query gradient", round(grad, 6))
    else:
        raise AssertionError("empty source accepted")
