import pytest
from solution import DynamicBatcher, AdaptiveDynamicBatcher

def test_integer_bounds():
    for v in (.5, True):
        with pytest.raises(ValueError):
            DynamicBatcher(2, 4).detokenize([0,65], v)
        with pytest.raises(ValueError):
            DynamicBatcher(2, v)
        with pytest.raises(ValueError):
            AdaptiveDynamicBatcher(2, 4, v)
    assert DynamicBatcher(2, 4).detokenize([0,65], 0) == ""
