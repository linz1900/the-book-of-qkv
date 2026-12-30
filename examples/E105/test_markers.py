import pytest
from solution import pack_videos


def test_reserved_and_empty():
    for opts in [dict(end="X"),dict(pad=True),dict(pad=1.5),dict(pad=-1),dict(end=4)]:
        with pytest.raises(ValueError):
            pack_videos([[[4]]],3,**opts)
    p, = pack_videos([[],[[]]],2)
    assert p.tokens == [-1,0] and p.valid == [True,False]
    assert p.video == [1,-1] and p.frame == [0,-1]
