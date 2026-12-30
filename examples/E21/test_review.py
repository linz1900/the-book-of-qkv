import torch, pytest
from solution import grouped_query_attention, grouped_query_attention_optimized

@pytest.mark.parametrize("causal", [False, True])
def test_half_score_overflow(causal):
    q = torch.full((1, 2, 6, 1), 300., dtype=torch.float16, requires_grad=True)
    k = torch.full((1, 2, 2, 1), 300., dtype=torch.float16, requires_grad=True)
    v = torch.tensor([2., 7.], dtype=q.dtype).view(1, 1, 2, 1).repeat(1, 2, 1, 1)
    output = grouped_query_attention(q, k, v, 6, 2, causal)
    expected = v.repeat_interleave(3, dim=2)
    torch.testing.assert_close(output, expected)
    reference = grouped_query_attention_optimized(q, k, v, 6, 2, causal)
    torch.testing.assert_close(output, reference)
    output.sum().backward()
    assert q.grad.isfinite().all() and k.grad.isfinite().all()
