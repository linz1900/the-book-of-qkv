import math

import pytest
import torch
from solution import apply_rope_with_scaling


def test_dynamic_key_on_first_extension():
    def rotate(n):
        x = torch.tensor([1., 0., 0., 0.]).expand(1, 1, n, 4)
        return apply_rope_with_scaling(x, x, torch.arange(n)[None], "dynamic", 16, 8)

    _, old = rotate(8)
    q, current = rotate(9)
    query = q[0, 0, 8]
    assert (query @ old[0, 0, 7]).item() == pytest.approx(math.cos(1 / 9))
    assert (query @ current[0, 0, 7]).item() == pytest.approx(math.cos(8 / 9))
    a, b = old[0, 0, 7, ::2]
    c, s = math.cos(-7 / 9), math.sin(-7 / 9)
    corrected = torch.stack([a * c - b * s, a * s + b * c])
    torch.testing.assert_close(corrected, current[0, 0, 7, ::2])


def test_derived_base_and_angle_must_be_finite():
    import pytest
    import torch
    from solution import apply_rope_with_scaling as rotate
    x = torch.ones(1, 1, 1, 256)
    for method, base in [("none", 1e-310), ("ntk", 1e308)]:
        with pytest.raises(ValueError):
            rotate(x, x, torch.tensor([[131072]]), method, 16, 8, theta=base)
