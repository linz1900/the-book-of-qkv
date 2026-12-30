import torch
from solution import DecoderBlock


def test_cross_attention_can_read_last_valid_source():
    layer = DecoderBlock(2, 1, 4).eval().cross_attn
    with torch.no_grad():
        for proj in (layer.W_q, layer.W_k, layer.W_v, layer.W_o):
            proj.bias.zero_()
            proj.weight.zero_()
        layer.W_v.weight.copy_(torch.eye(2))
        layer.W_o.weight.copy_(torch.eye(2))
    target = torch.zeros(1, 2, 2)
    keep = torch.tensor([[True, True, True, False]])
    for third, pad, expected in [(8., 100., 5.), (8., 400., 5.), (11., 400., 6.)]:
        memory = torch.tensor([[[2., 0.], [5., 0.], [third, 0.], [pad, 0.]]], requires_grad=True)
        y = layer(target, memory, memory, keep)
        torch.testing.assert_close(y[0, :, 0], torch.full((2,), expected))
        y[0, 0, 0].backward()
        torch.testing.assert_close(memory.grad[0, :, 0], torch.tensor([1/3, 1/3, 1/3, 0.]))
