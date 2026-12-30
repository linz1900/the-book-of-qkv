import torch
from solution import scaled_dot_product_attention


def test_blocked_row_zero_and_backward():
    torch.manual_seed(917)
    q, k, v = [torch.randn(1, 1, 2, 4, requires_grad=True) for _ in range(3)]
    mask = torch.tensor([[-torch.inf, -torch.inf], [0., 0.]])
    y, weights = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.equal(y[..., 0, :], torch.zeros_like(y[..., 0, :]))
    assert weights[..., 0, :].count_nonzero() == 0
    torch.testing.assert_close(weights[..., 1, :].sum(-1), torch.ones(1, 1))
    y.sum().backward()
    for t in (q, k, v):
        assert torch.isfinite(t.grad).all()
    assert q.grad[..., 0, :].count_nonzero() == 0
    assert v.grad.abs().sum() > 0


def test_large_half_scores():
    from solution import _scores_fp32
    x = torch.full((1, 2, 3, 4), 300., dtype=torch.float16, requires_grad=True)
    scores = _scores_fp32(x, x)
    assert (scores == 360000).all()
    probs = torch.softmax(scores, dim=-1)
    torch.testing.assert_close(probs, torch.full_like(probs, 1 / 3))
    probs[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all()


def test_forward_half_visible():
    q = torch.full((1, 1, 1, 4), 300., dtype=torch.float16)
    kv = q.expand(1, 1, 2, 4)
    values = torch.tensor([[[[1.], [5.]]]], dtype=q.dtype)
    result, w = scaled_dot_product_attention(q, kv, values)
    assert result.dtype == w.dtype == q.dtype
    assert result.item() == 3 and w.eq(.5).all()
