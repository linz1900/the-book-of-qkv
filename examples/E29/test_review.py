from solution import apply_rotary_pos_emb,apply_rotary_pos_emb_explicit
import pytest,torch
@pytest.mark.parametrize('fn',[apply_rotary_pos_emb,apply_rotary_pos_emb_explicit])
def test_small_base(fn):
    x=torch.ones(1,1,1,4)
    with pytest.raises(ValueError): fn(x,x,torch.tensor([[1]]),max_seq_len=3,base=1e-60)
