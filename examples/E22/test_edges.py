import pytest
import torch
from solution import AttentionWithDropout


@pytest.mark.parametrize("p, expected", [(1., 7.), (0., 4.)])
def test_bias_between_dropouts(p, expected):
    layer = AttentionWithDropout(1, 1, p, 1-p)
    with torch.no_grad():
        layer.v_proj.weight.fill_(1)
        layer.v_proj.bias.zero_()
        layer.out_proj.weight.fill_(1)
        layer.out_proj.bias.fill_(3)
    for training in (True, False):
        layer.train(training)
        x = torch.tensor([[[4.]]], requires_grad=True)
        assert layer.get_attention_weights(x).item() == 1.
        y = layer(x)
        assert y.item() == (expected if training else 11.)
        dx, db = torch.autograd.grad(y.sum(), (x, layer.out_proj.bias))
        assert db.item() == (p if training else 1.)
        assert dx.item() == (1. if training else 2.)


def test_large_dot_survives_both_interfaces():
    layer = AttentionWithDropout(1, 1).half().eval()
    with torch.no_grad():
        for mod in (layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj):
            mod.weight.fill_(1)
            mod.bias.zero_()
    x = torch.full((1, 1, 1), 300., dtype=torch.float16)
    assert layer(x).item() == 600
    assert layer.get_attention_weights(x).item() == 1
