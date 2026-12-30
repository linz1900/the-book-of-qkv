import pytest, torch
from solution import FlashAttentionCompat

def test_overflow_is_not_a_blocked_key():
    q = torch.zeros((1,1,1,1))
    v = q + 7
    attention = FlashAttentionCompat().eval()
    def read(bias):
        mask = torch.tensor([[bias]], dtype=torch.float64)
        return attention(q, q, v, attn_mask=mask)[0].item()
    assert read(-1e20) == 7
    assert read(-torch.inf) == 0
    for value in (-1e40, 1e40):
        with pytest.raises(ValueError):
            read(value)
