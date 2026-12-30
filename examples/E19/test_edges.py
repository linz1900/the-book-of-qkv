import pytest
import torch
from solution import AdvancedMultiHeadAttention


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32])
def test_mask_cannot_create_new_rows(dtype):
    layer = AdvancedMultiHeadAttention(12, 3, 6)
    q = torch.zeros(1, 12)
    kv = torch.zeros(4, 12)
    with pytest.raises(ValueError, match="mask"):
        layer(q, kv, kv, mask=torch.zeros(2, 1, 4, dtype=dtype))
    mask = ~torch.eye(3, 4, dtype=torch.bool).view(1, 3, 1, 4)
    if dtype == torch.float32:
        mask = torch.zeros_like(mask, dtype=dtype).masked_fill(mask, -torch.inf)
    out, w = layer(q, kv, kv, mask=mask, return_attention=True)
    assert out.shape == (1, 12) and w.shape == (3, 1, 4)
    assert w.argmax(-1).flatten().tolist() == [0, 1, 2]


def test_integer_dimensions_are_not_just_numerically_equal():
    import pytest
    from solution import AdvancedMultiHeadAttention
    for dims in [(12., 3, 6), (12, 3., 6), (12, True, 6), (12, 3, 6.)]:
        with pytest.raises(ValueError):
            AdvancedMultiHeadAttention(*dims)
