import math
import pytest
from solution import beam_search


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("next_scores,winner", [
    ((-math.inf, 0.), (0, 1)), ((0., 0.), (1,))])
def test_equal_upper_bound_requires_tiebreak(stop, next_scores, winner):
    def model(prefix):
        return next_scores if prefix else (0., 0.)

    best, = beam_search(model, width=1, eos=1, alpha=0, max_new=2,
                        early_stopping=stop)
    assert best.tokens == winner and best.ended
    assert best.logp == pytest.approx(-math.log(2))
