from solution import MultiHeadAttention
import torch, pytest

def test_shapes_and_bias_on_empty_row():
    m = MultiHeadAttention(4, 2, batch_first=True)
    x = torch.randn(1, 2, 4)
    y, weights = m(x, x, x, torch.ones(2, 2, dtype=torch.bool))
    assert weights.count_nonzero() == 0
    torch.testing.assert_close(y, m.out_proj.bias.expand_as(y))
    for bad in (x.repeat(2, 1, 1), x[:, :, :3], x[:, :0]):
        with pytest.raises(ValueError):
            m(x, bad, bad)
    with pytest.raises(ValueError):
        m(x, x, x, torch.ones(2, 2, dtype=torch.float64))
