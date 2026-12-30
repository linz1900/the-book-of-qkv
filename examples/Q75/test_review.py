import pytest
import torch
from solution import LayerWiseRoPE


def test_positive_dimensions_and_absolute_row_indices():
    for width, count in [(0, 1), (8, 0), (-2, 1)]:
        with pytest.raises(ValueError):
            LayerWiseRoPE(width, count, [.5]*count, 16)
    m = LayerWiseRoPE(8, 2, [.5, .01], 16)
    x = torch.ones(1, 1, 2, 8)
    p = torch.tensor([[10, 11]])
    assert m.get_rotary_dim(1) == 0 and m.get_rotary_pct(1) == 0
    torch.testing.assert_close(m.apply_rope_layer(x,x,1,p)[0], x)
    out = m.apply_rope_layer(x,x,0,p)[0]
    torch.testing.assert_close(out[0,0,:,0], p.float()[0].cos() - p.float()[0].sin())
    for index in [-1, 2, True, 0.]:
        for fn in (m.get_rotary_dim, m.get_rotary_pct,
                   lambda i:m.apply_rope_layer(x, x, i, p)):
            with pytest.raises(ValueError):
                fn(index)
