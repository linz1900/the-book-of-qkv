import numpy as np
from solution import stable_softmax_with_temperature

def test_finite_subtraction_overflow():
    x = np.array([[-1e308, 1e308], [1e308, 1e308], [0., 1e308]])
    p = stable_softmax_with_temperature(x, 1e308)
    expected = np.exp([[-2., 0.], [0., 0.], [-1., 0.]])
    np.testing.assert_allclose(p, expected / expected.sum(axis=1, keepdims=True), atol=1e-14)
    np.testing.assert_array_equal(stable_softmax_with_temperature(x, 1e-60),
                                  [[0., 1.], [.5, .5], [0., 1.]])
