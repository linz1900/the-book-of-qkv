import pytest
from solution import Resampler


def test_integral_rounds():
    for r in (True, 1.5, 0):
        with pytest.raises(ValueError):
            Resampler(1,1,1,r)
