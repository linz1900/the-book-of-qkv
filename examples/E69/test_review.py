import pytest
import torch
from solution import token_healing


def test_check_shapes_types_devices_and_integer_budget_before_indexing():
    ids=torch.tensor([[1,0]],dtype=torch.int32)
    scores=torch.zeros(1,2)
    assert token_healing(ids,scores,{},0).tolist()==[[1,0]]
    for p,s in [(ids,scores[0]),(ids[0],scores),(ids.float(),scores),
                (ids,scores.long()),(ids,scores.to('meta'))]:
        with pytest.raises(ValueError):
            token_healing(p,s,{},0)
    for n,pad in [(True,None),(.5,None),(2,True),(2,.5),(2,-1)]:
        with pytest.raises(ValueError):
            token_healing(ids,scores,{},n,fallback_token_id=pad)
