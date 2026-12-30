import pytest
from solution import MultiHeadAttention

@pytest.mark.parametrize("width, heads", [(0, 1), (2, 0), (2, -1), (3, 2)])
def test_invalid_attention_dims(width, heads):
    with pytest.raises(ValueError):
        MultiHeadAttention(width, heads)
