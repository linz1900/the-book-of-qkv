import torch
from solution import FusedDecoder

def test_empty_target_is_connected_and_finite():
    model=FusedDecoder().half()
    with torch.no_grad():
        model.readout.weight.zero_()
        model.readout.bias.fill_(4000)
    scores,_,_,loss=model(torch.tensor([1]))
    assert torch.isinf(scores.sum()) and loss.item()==0
    loss.backward()
    assert model.readout.bias.grad.eq(0).all()
