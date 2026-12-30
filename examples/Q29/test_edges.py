import math
import pytest
import torch
from solution import apply_rotary_pos_emb, precompute_freqs_cis


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sparse_lookup_in_two_requests(dtype):
    ids = torch.tensor([[0, 7], [7, 0]])
    x = torch.tensor([1, 0, 0, 0, 7, 8], dtype=dtype).repeat(2, 3, 2, 1)
    with pytest.raises(ValueError):
        apply_rotary_pos_emb(x, x, *precompute_freqs_cis(4, 2), ids, 4)
    tables = precompute_freqs_cis(4, 8)
    expected = x.clone()
    expected[0, :, 1, 0] = expected[1, :, 0, 0] = math.cos(7)
    expected[0, :, 1, 2] = expected[1, :, 0, 2] = math.sin(7)
    for y in apply_rotary_pos_emb(x, x, *tables, ids, 4):
        torch.testing.assert_close(y, expected)
        assert torch.equal(y[..., 4:], x[..., 4:])
