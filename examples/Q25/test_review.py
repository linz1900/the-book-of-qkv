import torch
from solution import RMSNorm

def test_tiny_epsilon_zero_and_nonzero():
    x = torch.tensor([[0., 0.], [1e-30, 1e-30]], requires_grad=True)
    y = RMSNorm(2, eps=1e-60)(x)
    torch.testing.assert_close(y, torch.tensor([[0., 0.], [2**-.5, 2**-.5]]))
    y.sum().backward()
    assert x.grad.isfinite().all()
