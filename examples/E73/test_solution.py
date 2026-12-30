from solution import Decoder, compare
import pytest

def test_two_passes():
    assert compare([2,4,6],[8]) == ([4,5],[4,5],[(0,2),(0,4),(0,6),(0,8)],4,7)
    d = Decoder()
    assert d.feed([],[]) is None
    assert d.feed([2,0,6,99],[1,1,1,0]) == 8/3
    assert d.feed([4]) == 3
    assert d.replace_suffix(0,[6,0,6,4]) == 4
    assert d.projected == 8
    with pytest.raises(ValueError):
        d.replace_suffix(0,[float("nan")])
    assert d.feed([]) == 4
