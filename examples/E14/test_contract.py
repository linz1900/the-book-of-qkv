from math import log
import pytest
import torch
from torch.nn import functional as F
from solution import scaled_dot_product_attention as read


def sample(n=2, m=3):
    torch.manual_seed(1903)
    return (torch.randn(2, 3, t, d, requires_grad=True)
            for t, d in [(n, 16), (m, 16), (m, 24)])


@pytest.mark.parametrize("s,v", [(-2., 0.), (1., 100.), (6., 99.)])
def test_hidden_key_invariance_and_late_mask(s, v):
    q = torch.ones(1, 1, 1, 2)
    k = torch.tensor([[[[1., 0.], [0., 1.], [s, 0.]]]], requires_grad=True)
    values = torch.tensor([[[[2.], [6.], [v]]]], requires_grad=True)
    y, w = read(q, k, values, torch.tensor([[0., 0., -torch.inf]]))
    assert y.item() == 4. and w.flatten().tolist() == [.5, .5, 0.]
    y.sum().backward()
    assert k.grad[0, 0, 2].abs().sum() == values.grad[0, 0, 2].abs().sum() == 0.
    late = read(q, k, values)[1][..., :2]
    assert late.sum() < 1 and (late @ values[..., :2, :]).item() < 4.


def test_additive_bias_is_not_scaled():
    q = torch.ones(1, 1, 1, 4)
    y, w = read(q, q.expand(-1, -1, 2, -1), torch.tensor([[[[3.], [9.]]]]),
                torch.tensor([[0., log(2)]]))
    torch.testing.assert_close(w.flatten(), torch.tensor([1/3, 2/3]))
    assert y.item() == pytest.approx(7.)


def test_combine_masks_then_compare_with_builtin():
    q, k, v = sample(n=8, m=10)
    bias = torch.zeros(2, 1, 1, 10)
    bias[0, :, :, -2:] = -torch.inf
    bias[1, :, :, 0] = -torch.inf
    y, w = read(q, k, v, bias, is_causal=True)
    allowed = torch.ones(8, 10, dtype=torch.bool).tril() & bias.isfinite()
    torch.testing.assert_close(y, F.scaled_dot_product_attention(q, k, v, attn_mask=allowed),
                               atol=1e-5, rtol=0)
    assert w[1, :, 0].count_nonzero() == 0
    assert w[0, :, 0, 0].eq(1).all()
    torch.testing.assert_close(y, read(q, k, v, allowed)[0])
    out, coeff = read(q, k, v, bias)
    assert coeff[0, :, :, -2:].count_nonzero() == 0
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=bias),
                               atol=1e-5, rtol=0)


@pytest.mark.parametrize("n,m", [(0, 3), (2, 0), (0, 0)])
def test_zero_length_axes(n, m):
    q, k, v = sample(n, m)
    y, w = read(q, k, v, is_causal=True)
    assert y.shape == (2, 3, n, 24) and y.count_nonzero() == 0
    assert w.shape == (2, 3, n, m)
    y.sum().backward()
    for x in (q, k, v):
        assert x.grad.count_nonzero() == 0


def test_post_dropout_contract():
    q, k, v = sample()
    y, w = read(q, k, v, dropout_p=.5)
    torch.testing.assert_close(y, w @ v)
    assert not torch.allclose(w.sum(-1), torch.ones_like(w[..., 0]))
    base = read(q, k, v, dropout_p=.5, training=False)[1]
    assert ((w == 0) | (w == 2 * base)).all()


def test_invalid_input():
    q, k, v = sample()
    for mask in [torch.zeros(2, 3, 4), torch.ones(3, dtype=torch.long),
                 torch.tensor([float('nan')]), torch.tensor([torch.inf])]:
        with pytest.raises(ValueError):
            read(q, k, v, mask)
    for x, z, u in [(q[0], k, v), (q, k, v[..., :2, :]), (q, k[:1], v),
                    (q[:, :1], k, v), (q.double(), k, v),
                    (q[..., :0], k[..., :0], v)]:
        with pytest.raises(ValueError):
            read(x, z, u)


def test_backward_mask_and_bias():
    q, k, v = [torch.randn(1, 1, 2, 2, dtype=torch.float64, requires_grad=True)
               for _ in range(3)]
    bias = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda *xs: read(*xs, is_causal=True), (q, k, v, bias))
