import pytest
from solution import Mixer


def test_binary_fraction_just_below_boundary():
    m = Mixer({"a": [1], "b": [2]}, {0: {"a": 3, "b": 7}})
    assert int(.3 * 10) == 3
    assert m.draw(.3) == ("a", 1)


def test_exhaustion_cannot_advance_to_later_stage():
    m = Mixer({"a": [1], "b": [2, 3], "c": [4]},
              {0: {"a": 3, "b": 1, "c": 0}, 4: {"a": 0, "b": 0, "c": 1}})
    assert [m.draw(u) for u in (.75, 0., 0.)] == [("b", 2), ("a", 1), ("b", 3)]
    before = m.snapshot()
    with pytest.raises(StopIteration):
        m.draw()
    assert before == m.snapshot()
