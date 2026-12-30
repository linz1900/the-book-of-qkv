import torch
from solution import CompressedKVCache


def test_tied_importance_and_oversized_rank():
    k = torch.zeros(1, 1, 4, 2)
    v = torch.ones_like(k)
    q = k[:, :, :2]
    for threshold, retained in [(.24, 4), (.25, 0)]:
        c = CompressedKVCache(1, 2, 4)
        c.append(k, v, "prune", queries=q, keep_recent=0, importance_threshold=threshold)
        assert c.current_size == retained
        torch.testing.assert_close(c.compute_attention(q), torch.full_like(q, retained / 4))
    c = CompressedKVCache(1, 2, 4)
    c.append(k, v, "low_rank", rank=3)
    torch.testing.assert_close(c.get_kv(), (k, v))
    assert c.get_compression_stats()["payload_bytes"] == 64


def test_fp16_subtraction_cannot_hide_excess_error():
    k = torch.zeros(1, 1, 20, 1, dtype=torch.float16)
    v = torch.full_like(k, -.0001)
    v[:, :, :10] = 2
    c = CompressedKVCache(1, 1, 20)
    c.append(k, v)
    assert c.auto_compress(2, 1., k[:, :, :1])["params"] is None
    torch.testing.assert_close(c.get_kv(), (k, v))
