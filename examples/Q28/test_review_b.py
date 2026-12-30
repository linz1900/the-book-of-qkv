import torch
from solution import TransformerBlock, analyze_gradient_flow

def test_probe_sees_post_norm_gradient():
    torch.manual_seed(9)
    block = TransformerBlock(4, 2, 8, dropout=0., norm_strategy="post")
    x = torch.tensor([[[1., 2., 3., 4.]]])
    y, _ = block(x)
    y.sum().backward()
    w = block.attention.qkv_proj.weight
    assert w.grad.norm().item() < 1e-5
    result = analyze_gradient_flow(block, x)
    actual = result["attention.qkv_proj.weight_grad_norm"]
    block.zero_grad()
    y, _ = block(x)
    (y * torch.linspace(-1., 1., 4)).sum().backward()
    assert actual == w.grad.norm().item() and actual > 1e-3
