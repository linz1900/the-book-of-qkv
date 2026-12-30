import math

import pytest
import torch
from solution import LayerWiseRoPE


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_one_percent_pair_and_suffix(dtype):
    pos = torch.tensor([[1]])
    for width, rotated in [(64, 0), (128, 2)]:
        rope = LayerWiseRoPE(width, 2, [.01, 1.], 2)
        assert rope.get_rotary_pct(0) == rotated / width
        x = torch.zeros(1, 1, 1, width, dtype=dtype)
        x[..., 0], x[..., 2] = 1, 7
        x.requires_grad_()
        y, _ = rope.apply_rope_layer(x, x, 0, pos)
        want = x.detach().clone()
        if rotated:
            want[..., 0], want[..., 1] = math.cos(1), math.sin(1)
        torch.testing.assert_close(y, want)
        (3 * y[..., 2]).sum().backward()
        grad = torch.zeros_like(x)
        grad[..., 2] = 3
        torch.testing.assert_close(x.grad, grad)
        full, _ = rope.apply_rope_layer(x, x, 1, pos)
        assert full[..., 1].item() == 0
        torch.testing.assert_close(full[..., width // 2], x.new_full((1, 1, 1), math.sin(1)))
