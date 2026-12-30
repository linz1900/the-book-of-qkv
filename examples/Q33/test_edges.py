import math
import pytest
import torch
from solution import FixedRoPE, BuggyRoPE


def test_head_axis_expands_before_reshape():
    x = torch.ones(1, 3, 1, 2)
    with pytest.raises(RuntimeError):
        BuggyRoPE(2)(x)
    assert FixedRoPE(2)(x).shape == x.shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [32, 64, 128, 256])
def test_one_position_per_request(dtype, width):
    x = torch.zeros(2, 1, 3, width, dtype=dtype)
    x[..., 0] = 1
    y = FixedRoPE(width)(x, torch.tensor([[1], [0]]))
    expected = x.clone()
    expected[0, :, :, 0] = math.cos(1)
    expected[0, :, :, 1] = math.sin(1)
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cast_module_keeps_identical_phases(dtype):
    x = torch.zeros(1, 8192, 1, 32, dtype=dtype)
    x[..., ::2] = 1
    layer = FixedRoPE(32, 8192).to(dtype)
    ids = torch.arange(8192)[None]
    assert torch.equal(layer(x), layer(x, ids))
