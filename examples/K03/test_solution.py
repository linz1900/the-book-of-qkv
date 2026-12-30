import pytest
from solution import decode

def test_shrink():
    assert decode("ABC", [[4,0,7],[5,8]]) == ({"A":[4,5],"B":[0],"C":[7,8]},["A","C"])
    with pytest.raises(ValueError):
        decode("ABC", [[4,0,7],[5,8,1]])
    assert decode("A", [[0],[3]]) == ({"A":[0]},[])
    assert decode([], []) == ({},[])
