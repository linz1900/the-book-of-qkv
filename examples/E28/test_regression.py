import torch,pytest
from solution import apply_rotary_pos_emb as apply, precompute_freqs_cis as tables

def test_partial():
    q=torch.randn(1,2,4,32)
    y,_=apply(q,q,*tables(16,4),rotary_dim=16)
    assert torch.equal(y[...,16:],q[...,16:])
