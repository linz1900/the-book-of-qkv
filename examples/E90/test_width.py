import pytest
from solution import Projector


def test_widths():
    for width in (1.5,True,0):
        with pytest.raises(ValueError):
            Projector(3,width,5)
