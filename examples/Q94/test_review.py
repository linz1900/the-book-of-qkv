import torch
from solution import mirostat_sampling
from archive_variant import archived_rule


def test_same_linear_perplexity_reveals_archived_units_and_candidate_order():
    x=torch.tensor([[.9,.1]],dtype=torch.double).log()
    new,_=mirostat_sampling(x,4.,1,initial_mu=3.,eos_token_id=-1)
    old,_=archived_rule(x,4.,1,initial_mu=3.,eos_token_id=-1)
    assert new.item()==0 and old.item()==1
    _,new_hist=mirostat_sampling(x,4.,1,eos_token_id=-1)
    _,old_hist=archived_rule(x,4.,1,eos_token_id=-1)
    assert new_hist.item()==4 and old_hist.item()==8


def test_default_end_token_freezes_the_first_update(monkeypatch):
    p=torch.tensor([[.5,.25,.125,.125]],dtype=torch.double).log()
    def draw(probs,n,generator=None):
        return torch.tensor([[2 if probs[0,2]>0 else 0]])
    monkeypatch.setattr(torch,'multinomial',draw)
    ids,hist=mirostat_sampling(p,4.,3,.5,3.)
    assert ids.tolist()==[[2,2,2]] and hist.tolist()==[[3.,2.5,2.5]]
    ids,hist=mirostat_sampling(p,4.,3,.5,3.,-1)
    assert ids.tolist()==[[2,0,2]] and hist.tolist()==[[3.,2.5,3.]]
