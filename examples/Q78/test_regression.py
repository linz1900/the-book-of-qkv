import torch
import pytest
from solution import *

def test_total_norm_is_not_entry_size():
    a=RoPEGradientAnalyzer(64)
    ids=torch.arange(16).repeat(2,1)
    x=torch.full((2,4,16,64),1e-8)
    for y,expected in [(x,False),(x*.01,True)]:
        stats=a.analyze_backward(y,None,ids)
        assert stats["k_grad_norm"] is None
        assert any("Vanishing" in s for s in stats["anomalies"])==expected

def test_widely_separated_positions():
    x=torch.ones(1,2,2,4)
    a=RoPEGradientAnalyzer(4,position_bin_size=2)
    out=a.analyze_backward(x,x,torch.tensor([[1,10000001]]))
    assert len(out['per_position_stats'])==2
