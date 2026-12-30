import pytest
import torch
from solution import MultiQueryAttentionWithRoPE


@pytest.mark.parametrize("boolean", [True, False])
def test_masked_rope_attention_forward_and_backward(boolean):
    layer = MultiQueryAttentionWithRoPE(2, 1).half()
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.eye(2))
    x = torch.tensor([[[300., 300.], [7., 8.]]], dtype=torch.float16, requires_grad=True)
    mask = torch.tensor([[0., -torch.inf], [-torch.inf, -torch.inf]])
    out = layer(x, torch.tensor([[0, 1]]), mask.isfinite() if boolean else mask)
    assert out.tolist() == [[[300., 300.], [0., 0.]]]
    out.sum().backward()
    assert x.grad.tolist() == [[[1., 1.], [0., 0.]]]
    assert all(p.grad.isfinite().all() for p in layer.parameters())


def test_zero_kv_heads_raise_before_division():
    from solution import apply_rope_mqa
    q = torch.ones(1, 2, 1, 2)
    empty = q[:, :0]
    with pytest.raises(ValueError, match="positive"):
        apply_rope_mqa(q, empty, empty, torch.tensor([[0]]), 2, num_kv_heads=0)
    with pytest.raises(ValueError, match="positive"):
        MultiQueryAttentionWithRoPE(4, 2, num_kv_heads=0)
