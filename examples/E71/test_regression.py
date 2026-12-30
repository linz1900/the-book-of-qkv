import torch
import pytest
from solution import *

def test_eos_is_not_zero():
    x = torch.tensor([[0., 0., 100.], [100., 0., 0.]])
    assert classifier_free_guidance_sampling(x,x,1,4,top_k=1).tolist() == [[2]*4,[0]*4]
    assert classifier_free_guidance_sampling(x[:1],x[:1],1,4,top_k=1).tolist() == [[2]*4]

def test_empty_support():
    x = torch.ones(1,3)
    with pytest.raises(ValueError):
        classifier_free_guidance_sampling(x,x,1,4,top_k=0)
