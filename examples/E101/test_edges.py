import pytest
from solution import join_images


@pytest.mark.parametrize("last,total", [([9], 9), ([], 8)])
def test_last_closing_marker_counts_even_when_empty(last, total):
    images = [[4, 5], [], last]
    stream = join_images(images, max_tokens=total)
    assert stream.offsets == [(0, 4), (4, 6), (6, total)]
    assert stream.segments[5:7] == [1, 2]
    assert [stream.segment(i)[1:-1] for i in range(3)] == images
    with pytest.raises(ValueError):
        join_images(images, max_tokens=total - 1)
