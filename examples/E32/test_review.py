from solution import alibi_attention
import pytest,torch
def test_empty_query_width():
    x=torch.empty(1,1,3,0)
    with pytest.raises(ValueError): alibi_attention(x,x,x)
