from solution import precompute_freqs_cis
import pytest
def test_underflowing_base():
    with pytest.raises(ValueError): precompute_freqs_cis(4,2,theta=1e-60)
