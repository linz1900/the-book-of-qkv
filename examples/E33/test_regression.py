import torch
from solution import FixedRoPE

def test_position_ids():
    m=FixedRoPE(8)
    x=torch.randn(2,4,2,8)
    idx=torch.tensor([[2,0,3,1],[3,2,1,0]])
    fixed=x[:,0:1].expand(-1,4,-1,-1)
    torch.testing.assert_close(m(fixed,idx),m(fixed)[torch.arange(2)[:,None],idx])

def test_helper_uses_fixed_path_by_default():
    from solution import apply_rope, FixedRoPE
    x = torch.randn(2, 5, 3, 8)
    torch.testing.assert_close(apply_rope(x, 8), FixedRoPE(8)(x))
