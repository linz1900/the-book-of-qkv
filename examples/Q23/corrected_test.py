import torch
from solution import DecoderBlock

def test_training_stability_at_fixed_per_element_scale():
    torch.manual_seed(42)
    block=DecoderBlock(256,4,d_ff=1024,dropout=0.)
    opt=torch.optim.SGD(block.parameters(),lr=0.1)
    x=torch.randn(2,16,256)
    for _ in range(5):
        opt.zero_grad()
        loss=block(x).square().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in block.parameters())
        opt.step()
    assert torch.isfinite(block(x)).all()

