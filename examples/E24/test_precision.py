import pytest
import torch
from solution import RMSNorm


def test_half_overflow_and_underflow():
    model = RMSNorm(2, eps=1e-8).half()
    x = torch.tensor([[300., 300.], [0., 0.]], dtype=torch.half, requires_grad=True)
    y = model(x)
    torch.testing.assert_close(y, torch.tensor([[1., 1.], [0., 0.]], dtype=x.dtype))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("eps", [0, -1, float("nan"), float("inf")])
def test_bad_epsilon(eps):
    with pytest.raises(ValueError):
        RMSNorm(2, eps=eps)
