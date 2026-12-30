import pytest
import torch
from torch import nn
from solution import CheckpointedModel


@pytest.mark.parametrize("segments", [1, 2])
def test_running_statistics_change_only_once(segments):
    def run(enabled):
        bn = nn.BatchNorm1d(1, momentum=.5)
        net = nn.Sequential(bn, nn.Sigmoid())
        x = torch.tensor([[1.], [3.]], requires_grad=True)
        y = CheckpointedModel(net, enabled, segments).forward(x)
        y[0, 0].backward()
        assert bn.num_batches_tracked.item() == 1
        assert bn.running_mean.item() == 1.
        return y, x.grad, bn.weight.grad, bn.bias.grad, net.eval()(x)

    torch.testing.assert_close(run(True), run(False))


def test_two_registered_names_for_the_same_projection():
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(1, 1, bias=False)
            self.b = self.a
            nn.init.constant_(self.a.weight, 2)

        def forward(self, x):
            return self.b(self.a(x))

    for enabled in (False, True):
        m = Twice()
        y = CheckpointedModel(m, enabled, 2).forward(torch.ones(1, 1, requires_grad=True))
        y.sum().backward()
        assert y.item() == 4 and m.a.weight.grad.item() == 4
