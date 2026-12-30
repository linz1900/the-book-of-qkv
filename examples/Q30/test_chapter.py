import torch,pytest
from solution import apply_rotary_pos_emb as fast,apply_rotary_pos_emb_explicit as explicit
@pytest.mark.parametrize('fn',[fast,explicit])
def test_chunk(fn):
    x=torch.arange(36,dtype=torch.float32).reshape(1,1,9,4)
    a=fn(x,x,torch.arange(9)[None],9)[0]
    z=torch.cat((x[:,:,5:7],x[:,:,7:]))
    p=torch.tensor([[5,6],[7,8]])
    torch.testing.assert_close(fn(z,z,p,9)[0],torch.cat((a[:,:,5:7],a[:,:,7:])))
    for n in [-1,9]:
        with pytest.raises(IndexError):fn(z,z,p.new_full((2,2),n),9)
