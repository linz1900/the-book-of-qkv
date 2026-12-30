import numpy as np
import pytest
from solution import stable_softmax as soft, log_softmax, stable_softmax_with_temperature

def test_dtype_and_boundaries():
    assert soft(np.array([1,2],np.float16)).dtype==np.float32
    np.testing.assert_allclose(soft(np.array([1,2])), np.exp(log_softmax(np.array([1,2]))))
    with pytest.raises(ValueError):
        soft(np.full(2,-np.inf))
    assert stable_softmax_with_temperature(np.array([65000,63000],np.float16),.01)[0]==1
