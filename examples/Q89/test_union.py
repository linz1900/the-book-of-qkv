"""Independent regression cases for sparse position ownership and masking."""
import pytest
import torch
from solution import SparseKVCache


def test_duplicate_stride_must_not_bias_attention():
    c = SparseKVCache(1, 1, 3, 2, 4)
    k = torch.zeros(1, 1, 10, 1)
    v = torch.zeros_like(k)
    v[..., 8, :] = 1
    c.append(k, v)
    assert c.num_stored_tokens() == 6
    out = c.compute_sparse_attention(k[:, :, -1:])
    assert out.item() == pytest.approx(1/6)


def test_chunked_cache_matches_independent_causal_reference():
    gen = torch.Generator().manual_seed(77)
    x, y, q = [torch.randn(2, 2, 18, 3, generator=gen) for _ in range(3)]
    c = SparseKVCache(2, 3, 4, 3, 5)
    mask = c.get_attention_mask(18)
    for pos in range(18):
        c.append(x[:, :, pos:pos+1], y[:, :, pos:pos+1])
        ids = [i for i in range(pos+1) if i < 3 or i % 5 == 0 or i > pos-4]
        assert torch.isfinite(mask[pos]).nonzero().flatten().tolist() == ids
        k, v = c.get_sparse_kv(pos)
        torch.testing.assert_close(k, x[:, :, ids])
        torch.testing.assert_close(v, y[:, :, ids])
        u = q[:, :, pos:pos+1]
        p = (u @ x.transpose(-1, -2) / 3**.5 + mask[pos]).softmax(-1)
        torch.testing.assert_close(c.compute_sparse_attention(u), p @ y)
    opaque = torch.zeros(18, dtype=torch.bool)
    assert c.compute_sparse_attention(q[:, :, -1:], opaque).count_nonzero() == 0
    opaque[0] = True
    torch.testing.assert_close(c.compute_sparse_attention(q[:, :, -1:], opaque), y[:, :, :1])


def test_eviction_and_history():
    c = SparseKVCache(1, 1, 2, 1, 2, max_seq_len=5)
    x = torch.arange(11.).view(1, 1, 11, 1)
    c.append(x, x)
    x.zero_()
    assert c.get_sparse_kv()[0].flatten().tolist() == [0, 6, 8, 9, 10]
    assert c.num_stored_tokens() == 5
    with pytest.raises(ValueError, match="replay"):
        c.get_sparse_kv(4)


def test_pure_window_and_custom_pattern():
    x = torch.arange(9.).reshape(1, 1, 9, 1)
    a = SparseKVCache(1, 1, 3, 0, None)
    a.append(x, x)
    assert a.get_sparse_kv()[0].flatten().tolist() == [6, 7, 8]
    b = SparseKVCache(1, 1)
    b.set_pattern(2, [1, 4, 6], None)
    b.append(x, x)
    assert b.get_sparse_kv()[0].flatten().tolist() == [1, 4, 6, 7, 8]
    assert b.get_sparse_kv(8)[0].numel() == 5
    with pytest.raises(ValueError):
        b.append(x, x[..., :2, :])
    with pytest.raises(ValueError):
        SparseKVCache(1, 1, 4, 1, 0)

