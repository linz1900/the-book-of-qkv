import torch
from solution import apply_rotary_pos_emb
def test_direction():
    x=torch.tensor([1.,0,0,0,7,8]).view(1,1,1,6)
    y=apply_rotary_pos_emb(x,x,torch.tensor([[0.,1]]),torch.tensor([[1.,0]]),rotary_dim=4)[0]
    assert y.flatten().tolist()==[0.,0,1,0,7,8]
