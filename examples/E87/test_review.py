from solution import vision_language_alignment_loss as loss
import pytest,torch
def test_live_label_type_and_range():
    x=torch.ones(1,1)
    c=torch.zeros(1,1,2)
    z=torch.zeros_like(x,dtype=torch.int32)
    torch.testing.assert_close(loss(x,x,c,z,x)[0],loss(x,x,c,z.long(),x)[0])
    with pytest.raises(ValueError):loss(x,x,c,z+2,x)
def test_nan_must_be_inactive():
    x=torch.ones(1,1)
    c=torch.full((1,1,2),float('nan'))
    z=torch.zeros_like(x,dtype=torch.long)
    with pytest.raises(ValueError):loss(x,x,c,z,x)
    with pytest.raises(ValueError):loss(x,x,c,z,z,lambda_caption=float('nan'))
    assert loss(x,x,c,z,z)[0].isfinite()
