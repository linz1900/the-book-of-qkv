import torch
from torch import nn
from solution import process_interleaved_batch

def test_order_and_causal_readout():
    emb=nn.Embedding(8,1)
    ids=torch.tensor([[0,99,99,7]])
    a=torch.tensor([1.,2.]).view(1,2,1,1)
    b=torch.tensor([4.,5.,6.]).view(1,3,1,1)
    def read(u,v):
        x,mask=process_interleaved_batch(ids,[[u,v]],99,nn.Flatten(2),nn.Identity(),emb,attention_mask=torch.ones_like(ids))
        assert mask.tolist()==[[1]*7]
        return x
    first,second=read(a,b),read(b,a)
    assert first[0,1:6,0].tolist()==[1.,2.,4.,5.,6.]
    assert second[0,1:6,0].tolist()==[4.,5.,6.,1.,2.]
    def attend(x):
        return torch.nn.functional.scaled_dot_product_attention(x,x,x,is_causal=True)
    torch.testing.assert_close(attend(first)[:,:3],attend(read(a,b+10))[:,:3])
