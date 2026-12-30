import pytest
from solution import Window

@pytest.mark.parametrize("w",[1,2,3,5,8])
def test_chunks(w):
    xs = [10,20,30,40,50]
    for cut in range(6):
        c = Window(w)
        c.extend(xs[:cut])
        assert c.read() == list(enumerate(xs[:cut]))[-w:]
        c.extend(xs[cut:])
        assert c.read() == list(enumerate(xs))[-w:]
        assert c.next_position == 5
    with pytest.raises(ValueError):
        Window(0)
