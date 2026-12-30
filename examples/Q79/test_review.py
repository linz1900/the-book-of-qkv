import pytest
import torch
from solution import apply_rope_mqa


def test_nonempty_signed_positions_without_negative_indexing():
    q=torch.ones(2,4,2,4)
    k=q[:,:2]
    good=torch.tensor([[0,1]],dtype=torch.int32)
    a,b,c=apply_rope_mqa(q,k,k,good,4,2)
    assert a.shape==q.shape and b.shape==k.shape and c is k
    for p in [good.short(),good.float(),good[:,0],good[:,:0],good-1]:
        with pytest.raises(ValueError):
            apply_rope_mqa(q,k,k,p,4,2)
