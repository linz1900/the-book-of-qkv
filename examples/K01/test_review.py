from solution import Cache
import pytest

def test_invalid_pairs_are_atomic():
    with pytest.raises(ValueError):
        Cache([[]], 2)
    c = Cache(["A"], 2)
    with pytest.raises(ValueError):
        c.append("A", [(1, 10), 20])
    assert c.layers == [[[]], [[]]]
