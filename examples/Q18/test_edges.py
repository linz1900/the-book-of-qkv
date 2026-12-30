import numpy as np
import pytest
from solution import stable_softmax


def test_cast_before_or_after_centering():
    x = np.array([10000., 10001.])
    assert np.spacing(np.float16(10000)) == 8
    np.testing.assert_array_equal(stable_softmax(x.astype(np.float16), dtype=np.float64), [.5, .5])
    centered = (x - x.max()).astype(np.float16)
    np.testing.assert_allclose(stable_softmax(centered), stable_softmax(x), atol=1e-7)
    np.testing.assert_array_equal(stable_softmax(x[:, None]), np.ones((2, 1)))


def test_nonfinite_rows():
    x = np.array([[np.inf, 1., np.inf], [0., np.nan, 1.]])
    p = stable_softmax(x)
    np.testing.assert_array_equal(p[0], [.5, 0., .5])
    assert np.isnan(p[1]).all()
    with pytest.raises(ValueError):
        stable_softmax(np.full((1, 2), -np.inf))
