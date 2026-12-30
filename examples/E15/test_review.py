import numpy as np
from solution import stable_softmax_with_temperature

def test_small_positive_divisor():
    for dt in (np.float16, np.float32):
        x = np.array([[0, 1], [1, 1], [np.inf, 2]], dtype=dt)
        ans = stable_softmax_with_temperature(x, 1e-60)
        assert ans.dtype == np.float32
        np.testing.assert_array_equal(ans, [[0, 1], [.5, .5], [1, 0]])
