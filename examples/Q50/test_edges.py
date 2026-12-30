import pytest
from solution import Metrics, Report


def test_late_zero_token_rank_controls_synchronized_time():
    m = Metrics(2, 2)
    for step, rank, tokens, loss in [(7, 0, 3, 3), (7, 1, 1, 2),
                                     (8, 0, 6, 12), (9, 0, 2, 6), (9, 1, 2, 6)]:
        m.add(Report(step, rank, tokens, 1., loss, 0, 0))
    assert m.snapshot()["steps"] == [7, 9] and m.snapshot()["waiting"] == [8]
    late = Report(8, 1, 0, 3., 0., 0, 0)
    assert m.add(late)
    expected = dict(steps=[8, 9], waiting=[], tokens=10, tokens_per_s=2.5,
                    loss=2.4, accuracy=None)
    assert m.snapshot() == expected
    assert not m.add(late)
    with pytest.raises(ValueError):
        m.add(Report(8, 1, 0, 2., 0., 0, 0))
    assert m.snapshot() == expected


def test_loss_and_elapsed_time_can_both_overflow():
    from solution import Metrics, Report
    m = Metrics(1, 2)
    for i in range(2):
        m.add(Report(i, 0, 1, 1e308, 1e308, 0, 0))
    out = m.snapshot()
    assert out["loss"] == 1e308
    assert out["tokens_per_s"] == 1e-308
