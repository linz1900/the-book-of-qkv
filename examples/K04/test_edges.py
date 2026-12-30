from solution import Window


def test_oversize_chunk_after_partial_fill():
    w = Window(3)
    w.extend([10, 20])
    w.extend([30, 40, 50, 60, 70])
    assert w.read() == [(4, 50), (5, 60), (6, 70)]
    assert w.next_position == 7
    w.extend([80])
    assert w.slots[1] == (7, 80)
    assert w.read() == [(5, 60), (6, 70), (7, 80)]
