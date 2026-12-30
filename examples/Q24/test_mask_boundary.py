import pytest
import torch
from solution import DecoderBlock, EncoderBlock, MultiHeadAttention


def test_batch_equals_time_no_future_leak():
    torch.manual_seed(917)
    net = DecoderBlock(4, 2, 8).eval()
    x = torch.randn(2, 2, 4)
    source = torch.randn(2, 3, 4)
    causal = torch.ones(2, 2, dtype=torch.bool).tril()
    padding = torch.tensor([[True, True, False], [True, False, False]])
    y = net(x, source, causal, padding)
    changed = x.clone()
    changed[:, 1, 0] += 5
    torch.testing.assert_close(net(changed, source, causal, padding)[:, 0], y[:, 0])
    ref = torch.cat([net(x[i:i+1], source[i:i+1], causal, padding[i:i+1]) for i in range(2)])
    torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)
    source[~padding] += 30
    torch.testing.assert_close(net(x, source, causal, padding), y)


def test_no_source_is_an_error():
    x = torch.randn(2, 2, 4)
    keep = torch.tensor([[True, True], [False, False]])
    with pytest.raises(ValueError, match="source"):
        EncoderBlock(4, 2, 8)(x, keep)
    with pytest.raises(ValueError, match="source"):
        DecoderBlock(4, 2, 8)(x, x, memory_mask=keep)
    with pytest.raises(ValueError, match="ambiguous"):
        MultiHeadAttention(4, 2)(x, x, x, keep)
    with pytest.raises(ValueError, match="empty"):
        DecoderBlock(4, 2, 8)(x, x[:, :0])


def test_large_half_scores():
    from solution import _scores_fp32
    x = torch.full((1, 2, 3, 4), 300., dtype=torch.float16, requires_grad=True)
    scores = _scores_fp32(x, x)
    assert (scores == 360000).all()
    probs = torch.softmax(scores, dim=-1)
    torch.testing.assert_close(probs, torch.full_like(probs, 1 / 3))
    probs[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all()
