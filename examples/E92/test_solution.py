from solution import pool
import pytest

def test_order():
    assert pool([8,9,2,0,7],[1,0,1,1,1]) == [8,1,7]
    assert pool([8,9,-2,2,0],[0,0,1,1,0]) == [None,0,None]
    assert pool([],[]) == []
    assert pool([None,0],[0,1]) == [0]
    for mask in ([0,1],[],[2]):
        with pytest.raises(ValueError):
            pool([1],mask)
