import torch, pytest
from solution import DecoderBlock, MultiHeadAttention

def test_decoder_disallows_broadcast_memory():
    decoder = DecoderBlock(4, 2, 8, dropout=0.)
    target = torch.ones(2, 2, 4)
    for shape in [(1,4,4), (2,4,3), (4,4), (2,1,4,4)]:
        with pytest.raises(ValueError):
            decoder(target, torch.ones(shape))

def test_low_level_attention_input_axes():
    a = MultiHeadAttention(4, 2)
    q, k = torch.ones(2,2,4), torch.ones(2,4,4)
    for v in [k[:1], k[..., :3], k[:, :3], k[0]]:
        with pytest.raises(ValueError):
            a(q, k, v)
