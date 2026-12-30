import torch
import pytest
from solution import *

def test_excluded_token_is_never_sampled():
    tokens,trace = mirostat_sampling(torch.tensor([[-torch.inf,0.,-torch.inf]]),2.,5)
    assert tokens.tolist() == [[1]*5]
    assert torch.isfinite(trace).all()

def test_degenerate_eos_and_history():
    tokens,trace = mirostat_sampling(torch.tensor([[-torch.inf,-torch.inf,0.]]),2.,4)
    assert tokens.tolist()==[[2]*4]
    assert trace.tolist()==[[2.,3.,3.,3.]]

def test_all_masked_rejected():
    with pytest.raises(ValueError):mirostat_sampling(torch.full((1,4),-torch.inf),2.,3)
