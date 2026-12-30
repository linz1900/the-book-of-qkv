import pytest
from solution import load_clip,example_decoder


def test_frame_counts_checked_even_for_empty_clip():
    for total,size in [(.5,2),(True,2),(0,1.5),(0,True),(0,0)]:
        with pytest.raises(ValueError):
            load_clip(example_decoder,[],total,size)
    assert load_clip(example_decoder,[],0,2)[0] == []
