import torch, pytest
from solution import MultiQueryAttention

def test_empty_and_invalid_mqa():
    for args in ((2, 0), (2, -1), (0, 1), (2, 1, -0.1), (2, 1, 1.1)):
        with pytest.raises(ValueError):
            MultiQueryAttention(*args)
    m = MultiQueryAttention(2, 2)
    for shape in ((3, 3), (2, 3, 3), (2, 2, 3, 3)):
        out = m(torch.ones(2, 3, 2), torch.ones(shape, dtype=torch.bool))
        assert out.count_nonzero() == 0
