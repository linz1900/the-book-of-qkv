import pytest
import torch
from solution import RepetitionPenalizer, PenaltyType


def test_integer_check_before_promotion():
    z = torch.tensor([[-2.,4.,3.]])
    p = RepetitionPenalizer(PenaltyType.REPETITION,penalty=2.)
    for row in [[True, 0], [0,1.], [2**90], [None], [-1], [3]]:
        with pytest.raises(ValueError):
            p.apply(z, [row])
    for mode,expected in [("frequency",[-3.5,3.5,3.]), ("presence",[-3.,3.,3.])]:
        p = RepetitionPenalizer(mode,penalty_alpha=.5,penalty_beta=1.)
        assert p.apply(z,[[0,0,1,0]]).tolist() == [expected]
