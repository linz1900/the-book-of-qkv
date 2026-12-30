"""E90 · 视觉投影器 / Switchable vision projector."""
import torch
from torch import nn


class Projector(nn.Module):
    def __init__(self, vision_dim, hidden, middle, mode="linear"):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (vision_dim, hidden, middle)):
            raise ValueError("positive widths required")
        self.linear = nn.Linear(vision_dim, hidden)
        self.gate = nn.Linear(vision_dim, hidden)
        self.mlp = nn.Sequential(nn.Linear(vision_dim, middle),
                                 nn.GELU(), nn.Linear(middle, hidden))
        self.set_mode(mode)

    def set_mode(self, mode):
        if mode not in ("linear", "mlp", "gated"):
            raise ValueError("choose linear, mlp or gated")
        self.mode = mode

    def forward(self, x):
        if x.ndim not in (2, 3) or x.shape[-1] != self.linear.in_features:
            raise ValueError("expected [P,D] or [B,P,D] with vision width D")
        if self.mode == "mlp":
            return self.mlp(x)
        # 线性与门控共用内容投影。Reuse the value projection.
        y = self.linear(x)
        return y if self.mode == "linear" else y * torch.sigmoid(self.gate(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    m = Projector(2, 3, 5)
    x = torch.tensor([[[2., 4.], [3., 3.]]])
    with torch.no_grad():
        m.linear.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., 1.]]))
        m.gate.weight.copy_(torch.tensor([[0., 0.], [0., 0.], [1., -1.]]))
        m.linear.bias.zero_()
        m.gate.bias.zero_()
    assert m(x)[0, 0, 2] == 6
    for mode in ("linear", "mlp", "gated"):
        m.set_mode(mode)
        y = m(x)
        assert y.shape == (1, 2, 3)
        y.square().mean().backward()
    assert m.mlp[0].weight.grad is not None and m.gate.weight.grad is not None
    assert abs(y[0, 0, 2].item() - 0.71522) < 1e-5
    assert y[0, 1].tolist() == [1.5, 1.5, 3.]
    assert m(torch.tensor([[0., 1000.]]))[0, 2] == 0.
    try:
        m.set_mode("unknown")
    except ValueError:
        print(y.detach().tolist())
    else:
        raise AssertionError("invalid mode accepted")
