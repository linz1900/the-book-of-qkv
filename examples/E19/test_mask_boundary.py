import torch
from solution import AdvancedMultiHeadAttention


def test_blocked_row_and_gradient():
    torch.manual_seed(917)
    net = AdvancedMultiHeadAttention(4, 2).eval()
    x = torch.randn(1, 2, 4, requires_grad=True)
    mask = torch.tensor([[[True, True], [False, False]]])
    y = net(x, x, x, mask=mask)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y[:, 0], net.out_proj(torch.zeros(1, 4)))
    y[:, 0].sum().backward(retain_graph=True)
    assert x.grad.count_nonzero() == 0
    y[:, 1].sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

    float_mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill(mask, -torch.inf)
    y2, weights = net(x, x, x, mask=float_mask, return_attention=True)
    torch.testing.assert_close(y2, y)
    assert weights[:, :, 0].count_nonzero() == 0


def test_large_half_scores():
    from solution import _scores_fp32
    x = torch.full((1, 2, 3, 4), 300., dtype=torch.float16, requires_grad=True)
    scores = _scores_fp32(x, x)
    assert (scores == 360000).all()
    probs = torch.softmax(scores, dim=-1)
    torch.testing.assert_close(probs, torch.full_like(probs, 1 / 3))
    probs[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all()
