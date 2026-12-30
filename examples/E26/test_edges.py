import pytest
import torch
from solution import DecoderBlock


@pytest.mark.parametrize("activation, first", [("swiglu", 3.462117), ("geglu", 3.682689)])
def test_blocked_attention_still_has_a_gate(activation, first):
    block = DecoderBlock(2, 1, 1, activation=activation).eval()
    with torch.no_grad():
        block.ln2.bias.copy_(torch.tensor([2., -1.]))
        block.mlp.fc1.weight.copy_(torch.eye(2))
        block.mlp.fc2.weight.copy_(torch.tensor([[1.], [0.]]))
    x = torch.full((1, 1, 2), 4.)
    out = block(x, torch.zeros(1, 1))
    torch.testing.assert_close(out, torch.tensor([[[first, 4.]]]))


def test_single_token_half_precision_residual():
    from solution import DecoderBlock
    import torch
    layer = DecoderBlock(1, 1, 1, 0.).half().eval()
    with torch.no_grad():
        layer.ln1.bias.fill_(300)
        layer.attn.qkv_proj.weight.fill_(1)
        layer.attn.out_proj.weight.fill_(1)
        layer.mlp.fc2.weight.zero_()
    assert layer(torch.full((1, 1, 1), 4., dtype=torch.float16)).item() == 304
