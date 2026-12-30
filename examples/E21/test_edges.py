import pytest
import torch
from solution import grouped_query_attention, grouped_query_attention_optimized


@pytest.mark.parametrize("read", [grouped_query_attention, grouped_query_attention_optimized])
@pytest.mark.parametrize("groups", [1, 2, 6])
def test_group_multiplicity_over_time(read, groups):
    q = torch.zeros(1, 2, 6, 1)
    k = torch.zeros(1, 2, groups, 1)
    a = 2. + 5 * torch.arange(groups)
    b = 10. + 9 * torch.arange(groups)
    v = torch.stack([a, b]).reshape_as(k).requires_grad_()
    r = 6 // groups
    first = a.repeat_interleave(r)
    mean = ((a+b) / 2).repeat_interleave(r)
    full = read(q, k, v, 6, groups)
    causal = read(q, k, v, 6, groups, causal=True)
    torch.testing.assert_close(full.view(2, 6), torch.stack([mean, mean]))
    torch.testing.assert_close(causal.view(2, 6), torch.stack([first, mean]))
    causal.sum().backward()
    expected = torch.tensor([[1.5*r], [.5*r]]).expand(2, groups)
    torch.testing.assert_close(v.grad.view(2, groups), expected)
    with pytest.raises(ValueError):
        read(q, k, v, 6, 4)
