"""按音频有效帧等分时间，再投影到语言模型宽度。
Pool equally spaced valid frames, then project into the language model.
"""
from __future__ import annotations
import torch
from torch import nn, Tensor


class AudioAligner(nn.Module):
    """[B,T,D] -> [B,M,H]. Padding may occur on either side.

    有效帧以相同时间间隔采样。缺失时段若需要保留真实时长，应按时间戳另分窗。
    Valid frames represent equal durations. For timed gaps, bin by timestamps.
    """
    def __init__(self, feature_dim: int, lm_dim: int, slots: int):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (feature_dim, lm_dim, slots)):
            raise ValueError("widths and target length must be positive")
        self.slots = slots
        self.proj = nn.Linear(feature_dim, lm_dim, bias=False)

    def forward(self, x: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 3 or x.size(2) != self.proj.in_features:
            raise ValueError("expected [batch, time, feature_dim]")
        if not x.is_floating_point() or not x.size(0):
            raise ValueError("expected a nonempty floating point batch")
        if valid.shape != x.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("valid must be a boolean [batch,time] mask")
        if valid.device != x.device or x.device != self.proj.weight.device:
            raise ValueError("move module, features and mask to one device")
        lengths = valid.sum(1)
        if (lengths < self.slots).any():
            raise ValueError("downsampling needs at least one frame per slot")
        # 屏蔽后再求和。Replace invalid values before reductions, even NaNs.
        work = x.masked_fill(~valid.unsqueeze(-1), 0)
        if not torch.isfinite(work).all():
            raise ValueError("nonfinite valid frame")
        acc_type = torch.float64 if x.dtype == torch.float64 else torch.float32
        work = work.to(acc_type)
        # The ith slot covers [floor(i*n/m), floor((i+1)*n/m)).
        rank = valid.long().cumsum(1)
        group = ((rank * self.slots - 1) // lengths[:, None]).clamp_min(0)
        idx = group.unsqueeze(-1).expand_as(work)
        sums = work.new_zeros(x.size(0), self.slots, x.size(2))
        sums = sums.scatter_add(1, idx, work)
        counts = lengths.new_zeros(x.size(0), self.slots)
        counts.scatter_add_(1, group, valid.long())
        pooled = sums / counts.unsqueeze(-1)
        out = self.proj(pooled.to(self.proj.weight.dtype))
        if not torch.isfinite(out).all():
            raise FloatingPointError("nonfinite projected audio")
        return out, counts


if __name__ == "__main__":
    model = AudioAligner(2, 2, 2)
    with torch.no_grad():
        model.proj.weight.copy_(torch.eye(2))
    x = torch.tensor([[2.,4,6,8,10], [float("nan"),2,4,6,99]])
    x = torch.stack((x, 10*x), dim=-1).requires_grad_()
    valid = torch.tensor([[1,1,1,1,1], [0,1,1,1,0]], dtype=torch.bool)
    out, counts = model(x, valid)
    torch.testing.assert_close(out, torch.tensor([[[3.,30],[8,80]], [[2,20],[5,50]]]))
    assert counts.tolist() == [[2,3],[1,2]]
    out.sum().backward()
    assert (x.grad[~valid] == 0).all()
    try:
        model(x, torch.zeros_like(valid))
    except ValueError:
        pass
    else:
        raise AssertionError("an empty recording slipped through")
    print(out.detach().tolist(), counts.tolist())
