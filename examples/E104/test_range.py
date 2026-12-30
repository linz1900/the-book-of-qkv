import numpy as np
import pytest
from solution import sample_frames


def test_wide_changes():
    for x in (np.array([2**63,2**63,2**63+1],np.uint64),
              np.array([-2**63,-2**63+1,2**63-1],np.int64)):
        assert sample_frames(x[:,None],2,"scene")[1].tolist() == [0,2]
    v = np.finfo(np.float64).max
    with pytest.raises(FloatingPointError):
        sample_frames([[v],[-v]],2,"scene")
