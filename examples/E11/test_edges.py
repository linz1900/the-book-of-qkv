from solution import SequencePacker


def test_identical_blocks_different_occupancy():
    p = SequencePacker(3, 9)
    assert p.add_sample([9]) is None and p.add_sample([]) is None
    assert p.add_sample([9] * 4) == p.flush() == [9] * 3
    assert p.flush() is None
    assert p.get_stats() == dict(packing_efficiency=4/6,
        discard_ratio=1/5, avg_samples_per_sequence=1)


def test_recount_ten_slot_example():
    p = SequencePacker(10, 0)
    samples = [[1, 2, 3], [4, 5], [6, 7, 8], [9, 10, 11]]
    outputs = [p.add_sample(s) for s in samples] + [p.flush()]
    assert [row for row in outputs if row] == [
        [1, 2, 3, 0, 4, 5, 0, 6, 7, 8], [9, 10, 11] + [0] * 7]
    assert p.total_input_tokens == 11
    assert p.get_stats()["packing_efficiency"] == 13/20
