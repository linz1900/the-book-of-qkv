import math

import pytest
import torch
from solution import stable_apply_rotary_pos_emb as apply


@pytest.mark.parametrize("dtype,limit", [(torch.float32, 1e-5), (torch.float16, 1e-3)])
def test_last_inclusive_index(dtype, limit):
    q = torch.zeros(1, 1, 1, 32, dtype=dtype)
    q[..., 0] = 1
    p = torch.tensor([[131072]])
    with pytest.raises(ValueError):
        apply(q, q, p, 32)
    y, k = apply(q, -q, p, 32, max_position=131073)
    assert abs(y[..., 0].item() - math.cos(131072)) < limit
    assert abs(y[..., 16].item() - math.sin(131072)) < limit
    torch.testing.assert_close(k, -y)


def test_large_upstream_derivative_at_identity():
    q = torch.ones(1, 1, 1, 32, requires_grad=True)
    y, _ = apply(q, q, torch.tensor([[0]]), 32)
    (20000 * y[..., 0]).sum().backward()
    assert q.grad[..., 0].item() == 20000


def test_nonfinite_phase_rejected_before_reduction():
    q = torch.ones(1, 1, 1, 256)
    with pytest.raises(ValueError, match="phase"):
        apply(q, q, torch.tensor([[131072]]), 256, max_position=131073, theta=1e-310)
