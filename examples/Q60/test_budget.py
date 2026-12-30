import pytest
from solution import join_images


def test_boundary_markers_and_capacity():
    for options in [dict(begin="X"),dict(end=True),dict(max_tokens=3.5),
                    dict(max_tokens=True),dict(end=-1),dict(max_tokens=2)]:
        with pytest.raises(ValueError):
            join_images([[1]],**options)
    assert join_images([],max_tokens=0).tokens == []
