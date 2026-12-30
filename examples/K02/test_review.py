from solution import Decoder, compare
import pytest

def test_per_query_padding_and_append():
    a, b = Decoder(), Decoder()
    assert [a.feed_position(v) for v in (2, 0, 6)] == [2, 1, 8/3]
    assert [b.feed_position(v, ok) for v, ok in zip([8, 0, 0], [1, 0, 0])] == [8, None, None]
    assert b.feed([0], [0]) == 8
    assert [a.feed([4]), b.feed([2])] == [3, 5]

def test_large_but_finite_mean_and_failure():
    assert compare([1e308], [1e308])[:2] == ([1e308, 1e308], [1e308, 1e308])
    d = Decoder()
    assert d.feed([1e308, 1e308, -1e308, -1e308, 5.]) == 1.
    with pytest.raises(ValueError):
        d.feed([2, float("inf")])
    assert d.projected == len(d.cache) == 5
