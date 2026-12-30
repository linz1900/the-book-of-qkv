from solution import RMSNorm, compare_with_layernorm
import torch, pytest

@pytest.mark.parametrize("dtype, value", [(torch.float32, 1e20), (torch.float64, 1e200)])
def test_scale_before_squaring(dtype, value):
    x = torch.tensor([[value, value], [0., 0.], [value, -value]], dtype=dtype, requires_grad=True)
    y = RMSNorm(2).to(x)(x)
    torch.testing.assert_close(y, torch.tensor([[1.,1.], [0.,0.], [1.,-1.]], dtype=dtype))
    y[:, 0].sum().backward()
    assert x.grad.isfinite().all()
    assert x.grad[0, 0].item() > 0

def test_comparison_double_and_gradcheck():
    x = torch.tensor([[-2., 2.]], dtype=torch.double, requires_grad=True)
    rms, ln = compare_with_layernorm(x)
    assert rms.dtype == ln.dtype == x.dtype
    torch.testing.assert_close(rms, ln)
    assert torch.autograd.gradcheck(RMSNorm(2).double(), (x,))
