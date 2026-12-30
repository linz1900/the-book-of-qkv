import pytest
from solution import create_causal_mask, create_causal_mask_v2

@pytest.mark.parametrize("fn", [create_causal_mask, create_causal_mask_v2])
def test_length_boundary(fn):
    with pytest.raises(ValueError):
        fn(-1)
    assert fn(0).shape == (1, 1, 0, 0)
