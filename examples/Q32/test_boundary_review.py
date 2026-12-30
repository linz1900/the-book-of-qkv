import torch
import pytest
from solution import alibi_attention


@pytest.mark.parametrize("mode", ["signed", "distance"])
def test_half_precision_dot_product_before_scaling(mode):
    # 64 * 64 * 64 exceeds FP16 range, even though the scaled logit is finite.
    q = torch.full((1, 1, 2, 64), 64., dtype=torch.float16, requires_grad=True)
    v = torch.ones_like(q)
    v[:, :, 1] = 3
    y, w = alibi_attention(q, q, v, return_scores=True, mode=mode)
    expected, prob = alibi_attention(q.float(), q.float(), v.float(), return_scores=True, mode=mode)
    torch.testing.assert_close(w, prob)
    torch.testing.assert_close(y, expected.half())
    assert w[0, 0, 0].tolist() == [1., 0.]
    y.sum().backward()
    assert q.grad.isfinite().all()
