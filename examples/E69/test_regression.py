import torch
import pytest
from solution import *

def test_healing_mask_and_total_mask_are_different():
    prompt = torch.tensor([[2,0],[2,0]])
    x = torch.tensor([[-torch.inf,-torch.inf,5.],[-torch.inf]*3])
    with pytest.warns(RuntimeWarning, match="row 1"):
        y = token_healing(prompt,x,{0:"ab",1:"abc",2:"d"},2,fallback_token_id=1)
    assert y.tolist()==[[2,0,2,2],[2,0,1,1]]

def test_invalid_token_id_is_not_a_negative_index():
    out = token_healing(torch.tensor([[2,0]]),torch.tensor([[-torch.inf,0.]]),
                        {0:"x",-1:"xy"},0)
    assert out.tolist()==[[2,0]]
