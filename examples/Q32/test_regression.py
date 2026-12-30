import torch, pytest
from solution import alibi_attention, distance_penalty_attention, build_alibi_bias

def test_identical_content_exposes_sign():
    x=torch.zeros(1,2,4,4)
    _,penalty=distance_penalty_attention(x,x,x,return_scores=True)
    _,signed=alibi_attention(x,x,x,return_scores=True)
    assert (penalty[0,:,-1].diff()>0).all()
    assert (signed[0,:,-1].diff()<0).all()
    assert not penalty.triu(1).any()
    symmetric=build_alibi_bias(4,2,mode='distance')
    assert torch.equal(symmetric,symmetric.transpose(-1,-2))
    with pytest.raises(ValueError):
        build_alibi_bias(4,2,mode='other')
