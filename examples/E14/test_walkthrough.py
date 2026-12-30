from math import sqrt, exp
import pytest
from demo import experiment, finite_bias


def test_denominator_and_hidden_value_are_different_controls():
    for last, value in [(0., 99.), (0., -99.), (1., 99.)]:
        weights, clean, late, short = experiment(last, value)
        assert weights == [.5, .5, 0.]
        assert clean == short == 4.
        assert late == pytest.approx(8 / (2 + exp(last / sqrt(2))))
        assert late != pytest.approx(clean)


def test_finite_bias_is_not_scaled():
    w, y = finite_bias()
    assert w == pytest.approx([1/3, 2/3])
    assert y == pytest.approx(7)
