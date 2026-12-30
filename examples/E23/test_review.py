from solution import FlashAttentionCompat, AttentionBackend
import torch, pytest

@pytest.mark.parametrize("backend", [AttentionBackend.STANDARD, AttentionBackend.PYTORCH_SDPA])
def test_tail_and_upper_left_are_distinct(backend):
    layer = FlashAttentionCompat(force_backend=backend, enable_checks=True).eval()
    q, k = torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 5, 1)
    v = torch.eye(5).view(1, 1, 5, 5)
    tail = torch.arange(5)[None, :] <= torch.arange(3, 5)[:, None]
    for mask, causal, n in [(None, True, [1, 2]), (tail, False, [4, 5]), (tail, True, [1, 2])]:
        y, info = layer(q, k, v, attn_mask=mask, is_causal=causal)
        assert info["consistency_check_passed"] and info["backend"] == backend
        assert y[0, 0].count_nonzero(-1).tolist() == n
