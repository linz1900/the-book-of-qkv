import pytest
from solution import Decoder


def test_mean_hides_a_real_change():
    d = Decoder()
    assert d.feed([2, 4, 6, 8]) == 5
    assert d.replace_suffix(2, [9]) == 5
    expected = [(0, 2), (0, 4), (0, 9)]
    assert d.cache == expected and d.projected == 5

    def failed_input():
        yield 7
        raise RuntimeError("input stopped")

    with pytest.raises(RuntimeError):
        d.replace_suffix(1, failed_input())
    assert d.feed([]) == 5
    assert d.cache == expected and d.projected == 5
