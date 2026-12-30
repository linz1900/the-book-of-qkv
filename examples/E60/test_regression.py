import pytest
from solution import AdaptiveDynamicBatcher,DynamicBatcher,calculate_padding_ratio
@pytest.mark.parametrize("cls",[DynamicBatcher,AdaptiveDynamicBatcher])
def test_real_zero(cls):
    batch=cls(3,30)
    x=["","a\0","b\0c\0"]
    assert batch.process_batch(x)==[s[::-1] for s in x]
    assert batch.detokenize(batch.tokenize("a\0"))=="a\0"
    assert calculate_padding_ratio(x,batch)==1.
    with pytest.raises(ValueError):cls(0,20)
