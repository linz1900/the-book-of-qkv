import torch
import pytest
from solution import grouped_query_attention, grouped_query_attention_optimized

@pytest.mark.parametrize("fn",[grouped_query_attention,grouped_query_attention_optimized])
def test_attention_weights_sum_to_one(fn):
    torch.manual_seed(420)
    q=torch.randn(1,4,4,8)
    k=torch.randn(1,4,2,8)
    # [token, feature] -> [batch, token, kv_head, feature].
    v=torch.eye(4,8)[None,:,None,:].expand(1,4,2,8)
    out=fn(q,k,v,4,2)
    assert ((out >= 0) & (out <= 1 + 1e-5)).all() and not out[..., 4:].any()
    torch.testing.assert_close(out.sum(-1),torch.ones(1,4,4))
