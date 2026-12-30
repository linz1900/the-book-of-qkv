import pytest
import torch
from solution import SparseKVCache


def test_invalid_mask_axis_and_explicit_historical_row():
    c=SparseKVCache(1,1,3,0,2)
    x=torch.arange(5.).reshape(1,1,5,1)
    c.append(x*0,x)
    # At position 3, the local window requires index 1, now missing.
    with pytest.raises(ValueError,match='replay'):
        c.get_sparse_kv(3)
    q=x[:,:,:1]
    for m in (torch.ones(1,3), torch.ones(2,4), torch.ones(4,dtype=torch.long)):
        with pytest.raises(ValueError):
            c.compute_sparse_attention(q,m)
    assert c.compute_sparse_attention(q,torch.tensor(False)).item()==0
    assert c.compute_sparse_attention(q).item()==pytest.approx((0+2+3+4)/4)
