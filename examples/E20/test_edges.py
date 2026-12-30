import pytest
import torch
from solution import MultiQueryAttention


@pytest.mark.parametrize("block_second", [False, True])
def test_shared_value_gradient_is_a_sum(block_second):
    layer = MultiQueryAttention(2, 2)
    assert layer.k_proj.out_features == layer.v_proj.out_features == 1
    with torch.no_grad():
        layer.v_proj.weight.copy_(torch.tensor([[1., 0.]]))
        layer.out_proj.weight.copy_(torch.eye(2))
    x = torch.tensor([[[2., 0.], [6., 0.]]])
    mask = torch.ones(1, 2, 2, 2, dtype=torch.bool)
    mask[0, 0, 0, 0] = False
    mask[0, 1, 0, 1] = block_second
    y = layer(x, mask)[0, 0]
    assert y.tolist() == [2., 0. if block_second else 6.]
    y.sum().backward()
    assert layer.v_proj.weight.grad.tolist() == [[2. if block_second else 8., 0.]]
