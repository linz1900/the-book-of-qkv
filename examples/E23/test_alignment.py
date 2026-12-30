import pytest
import torch
from solution import FlashAttentionCompat, AttentionBackend


@pytest.mark.parametrize('which', [AttentionBackend.STANDARD, AttentionBackend.PYTORCH_SDPA])
def test_tail_queries(which):
    att = FlashAttentionCompat(force_backend=which).eval()
    q = torch.zeros(1, 1, 2, 5)
    k = torch.zeros(1, 1, 5, 5)
    v = torch.eye(5)[None, None]
    allowed = torch.arange(5)[None, :] <= torch.tensor([3, 4])[:, None]
    for mask, causal, counts in [(None, True, [1, 2]), (allowed, False, [4, 5]),
                                 (allowed, True, [1, 2])]:
        out, meta = att(q, k, v, mask, causal)
        assert meta["backend"] == which
        assert out[0, 0].count_nonzero(-1).tolist() == counts
        expected = torch.arange(5)[None, :] < torch.tensor(counts)[:, None]
        torch.testing.assert_close(out[0, 0], expected.float() / torch.tensor(counts)[:, None])
