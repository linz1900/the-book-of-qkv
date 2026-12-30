import numpy as np
import pytest
from solution import stable_softmax as soft, log_softmax, stable_softmax_with_temperature

def test_subnormal_values():
    # 1e-40 is normal in float64. The second iteration uses a true subnormal.
    for tiny in (1e-40,np.nextafter(0.,1.)):
        result = soft(np.arange(1, 4, dtype=np.float64) * tiny)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result.sum(), 1.0)
        np.testing.assert_array_equal(result, np.full(3, 1/3))
    assert (np.diff(soft(np.array([0.,1e-5,2e-5])))>0).all()

