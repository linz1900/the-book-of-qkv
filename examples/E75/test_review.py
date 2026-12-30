from solution import decode
import pytest

def test_bad_round_and_early_stop():
    with pytest.raises(ValueError):
        decode("A", [None])
    with pytest.raises(ValueError):
        decode([[]], [])
    def rounds():
        yield [4, 0, 7]
        yield [0, 0]
        raise AssertionError("exhausted requests should not consume input")
    assert decode("ABC", rounds()) == ({"A":[4, 0], "B":[0], "C":[7, 0]}, [])
