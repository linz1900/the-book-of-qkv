from unittest.mock import Mock
import pytest
import torch
from solution import FlashAttentionCompat, AttentionBackend


def test_out_of_memory_is_not_a_backend_mismatch(monkeypatch):
    layer = FlashAttentionCompat(force_backend=AttentionBackend.PYTORCH_SDPA).eval()
    error = torch.OutOfMemoryError("allocation failed")
    standard = Mock()
    monkeypatch.setattr(layer, "_pytorch_sdpa", Mock(side_effect=error))
    monkeypatch.setattr(layer, "_standard_attention", standard)
    q = torch.ones(1, 1, 2, 4)
    with pytest.raises(torch.OutOfMemoryError) as raised:
        layer(q, q, q)
    assert raised.value is error
    standard.assert_not_called()


@pytest.mark.parametrize("backend", [AttentionBackend.STANDARD, AttentionBackend.PYTORCH_SDPA])
def test_finite_bias_cannot_create_a_spurious_mask(backend):
    m = FlashAttentionCompat(force_backend=backend).eval()
    q = torch.ones(1, 1, 1, 1)
    with pytest.raises(ValueError, match="visible score"):
        m(q, q * -2e38, q * 7, attn_mask=q * -2e38)


@pytest.mark.parametrize("backend", [AttentionBackend.STANDARD, AttentionBackend.PYTORCH_SDPA])
def test_overflow_without_mask(backend):
    m = FlashAttentionCompat(force_backend=backend).eval()
    q = torch.full((1, 1, 1, 1), 1e20)
    with pytest.raises(ValueError, match="dot product"):
        m(q, -q, torch.full_like(q, 7))
