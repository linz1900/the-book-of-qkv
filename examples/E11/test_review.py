from solution import SequencePackerBestFit, SequencePacker
import pytest

def test_capacity_and_discard_denominator():
    for i in (0, -1, 1.5):
        with pytest.raises(ValueError):
            SequencePackerBestFit(4, 9, i)
        with pytest.raises(ValueError):
            SequencePackerBestFit(i, 9)
    p = SequencePacker(3, 9)
    assert p.add_sample([1, 2, 3, 4]) == [1, 2, 3]
    assert p.get_stats()["discard_ratio"] == 0.25
