import pytest
from solution import RoPECacheManager

@pytest.mark.parametrize('d,n,b', [(0,4,10.), (4,-1,10.), (4,4,0.), (4,4,float('nan')), (4,4,float('inf'))])
def test_construction(d,n,b):
    with pytest.raises(ValueError):
        RoPECacheManager(d,n,theta=b)
