import torch
from solution import RMSNorm


def test_cross_position_denominator():
    x = torch.tensor([[[1., 1.], [3., 3.]]], dtype=torch.float64, requires_grad=True)
    for shape, root, tail_grad, count in [
        (2, 2, 0., 2), ((2, 2), 6, -3/(4 * 6**1.5), 4)
    ]:
        layer = RMSNorm(shape, eps=1.).double()
        assert layer.weight.numel() == count
        first = layer(x)[0, 0, 0]
        torch.testing.assert_close(first, x.new_tensor(root**-.5))
        dx, = torch.autograd.grad(first, x)
        torch.testing.assert_close(dx[0, 1], x.new_full((2,), tail_grad))


def test_bad_scalar_shape_is_a_value_error():
    import pytest
    from solution import RMSNorm
    for shape in (None, 2.5):
        with pytest.raises(ValueError):
            RMSNorm(shape)
