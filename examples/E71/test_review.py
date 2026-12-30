import pytest
import torch
from solution import classifier_free_guidance_sampling as sample


def test_validate_before_allocating_results():
    x=torch.ones(1,2)
    for n,eos,options in [(2,2,{}),(2,-1,{}),(0,True,{}),(0,.5,{}),
                          (.5,1,{}),(True,1,{}),(-1,1,{}),(1,1,{'top_k':True}),
                          (1,1,{'top_p':True})]:
        with pytest.raises(ValueError):
            sample(x,x,1,n,eos_token_id=eos,**options)
    for a,b in [(x,x.long()),(x.long(),x),(x[0],x[0]),(x,x.to('meta'))]:
        with pytest.raises(ValueError):
            sample(a,b,1,1,eos_token_id=1)
    assert sample(x,x,1,0,eos_token_id=1).shape==(1,0)


def test_strict_cutoff_keeps_second_token_at_equality(monkeypatch):
    x=torch.zeros(1,2)
    def draw(p, num_samples):
        torch.testing.assert_close(p,torch.full_like(p,.5))
        return torch.tensor([[1]])
    monkeypatch.setattr(torch,'multinomial',draw)
    assert sample(x,x,1,1,top_p=.5,eos_token_id=1).item()==1


def test_nonfinite_guidance_even_for_zero_budget():
    x=torch.zeros(1,2)
    with pytest.raises(ValueError):
        sample(x.fill_(float("inf")),x,1,0,eos_token_id=1)
