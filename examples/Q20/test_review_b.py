import torch, pytest
from solution import grouped_query_attention, grouped_query_attention_optimized

@pytest.mark.parametrize("fn", [grouped_query_attention, grouped_query_attention_optimized])
def test_head_controls_and_width(fn):
    q, k = torch.zeros(1, 2, 6, 1), torch.zeros(1, 2, 2, 1)
    for h, g in [(6.,2), (6,2.), (True,2)]:
        with pytest.raises(ValueError):
            fn(q, k, k, h, g)
    with pytest.raises(ValueError):
        fn(q[..., :0], k[..., :0], k[..., :0], 6, 2)
