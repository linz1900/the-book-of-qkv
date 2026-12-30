import torch
import pytest
from solution import grouped_query_attention, grouped_query_attention_optimized

@pytest.mark.parametrize("fn",[grouped_query_attention,grouped_query_attention_optimized])
def test_invalid_head_group(fn):
    q=torch.zeros(1,4,4,8)
    k=v=torch.zeros(1,4,2,8)
    with pytest.raises(ValueError):
        fn(q,k,v,4,0)
