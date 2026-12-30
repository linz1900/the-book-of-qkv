import pytest
import torch
from solution import RepetitionPenalizer


def test_all_seen_presence_invisible_after_softmax():
    z = torch.tensor([[-2., 4., 3.]] * 2)
    history = [[], [0, 0, 1, 0, 2]]
    present = RepetitionPenalizer("presence", penalty_beta=1).apply(z, history)
    assert present.tolist() == [[-2, 4, 3], [-3, 3, 2]]
    torch.testing.assert_close(z.softmax(-1), present.softmax(-1))
    freq = RepetitionPenalizer("frequency", penalty_alpha=1).apply(z, history)
    assert freq.tolist() == [[-2, 4, 3], [-5, 3, 2]]
    assert z.tolist() == [[-2, 4, 3]] * 2


def test_detect_overflow_on_cast_back():
    with pytest.raises(OverflowError):
        RepetitionPenalizer(penalty=2).apply(
            torch.tensor([[-40000.]], dtype=torch.float16), [[0]])
