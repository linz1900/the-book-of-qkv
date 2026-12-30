import numpy as np
import pytest
from solution import ShardedAdam


def test_late_overflow_does_not_publish_other_shards():
    sh = ShardedAdam([1.,2.,3.],4)
    g = np.ones((4,3))
    g[:,2] = 1e300
    with pytest.raises(FloatingPointError):
        sh.update(g)
    assert sh.step == 0 and sh.gather().tolist() == [1.,2.,3.]
    assert all(not m.any() and not v.any() for _,_,m,v in sh.shards)
