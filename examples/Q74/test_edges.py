import torch
from torch import nn
from solution import GuardedSGD


class TwoScalars(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.))
        self.b = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        return (0.5 * self.a + 2 * self.b) * x


def test_late_overflow_cannot_write_first_parameter():
    net = TwoScalars()
    opt = GuardedSGD(net, 2e38, scale=1.)
    x = torch.tensor(1.)
    objective = lambda y, target: y
    report = opt.step(x, x, objective)
    assert report["failed"] == "update/b" and report["next_scale"] == 1
    assert [p.item() for p in net.parameters()] == [1., 1.]
    assert all(p.grad is None for p in net.parameters())
    opt.lr = 0.25
    assert opt.step(x, x, objective)["updated"]
    assert [p.item() for p in net.parameters()] == [0.875, 0.5]
