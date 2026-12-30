import torch
from solution import CrossAdapter


def test_nonfinite_padding_excluded_before_linear_layers():
    block = CrossAdapter(1, 2, gate=.2)
    with torch.no_grad():
        for p in block.attn.parameters():
            p.fill_(1)
    x = torch.ones(1, 1, 1)
    valid = torch.tensor([[True, False]])
    for pad in (0., float("nan")):
        block.zero_grad(set_to_none=True)
        v = torch.tensor([[[2., 3.], [pad, pad]]], requires_grad=True)
        y = block(x, v, valid)
        torch.testing.assert_close(y, 2 * x)
        y.sum().backward()
        torch.testing.assert_close(v.grad, torch.tensor([[[.2, .2], [0., 0.]]]))
        assert all(p.grad.isfinite().all() for p in block.parameters())
