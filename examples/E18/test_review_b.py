import torch, pytest
from solution import multi_head_attention

def test_temporary_layer_uses_query_dtype_and_mask_rules():
    x = torch.ones(2, 1, 4, dtype=torch.double)
    mask = torch.zeros(1, 2, 1, 2, dtype=x.dtype)
    y, w = multi_head_attention(x, x, x, 4, 2, attn_mask=mask)
    assert y.dtype == w.dtype == x.dtype and y.shape == x.shape
    for shape in [(3,2), (3,2,2), (1,2,1,3), (2,1,2,2)]:
        with pytest.raises(ValueError):
            multi_head_attention(x, x, x, 4, 2, attn_mask=torch.ones(shape, dtype=torch.bool))
