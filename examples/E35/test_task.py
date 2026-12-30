import torch,pytest
from solution import CopyHead, METHODS, batch, rotate
torch.set_num_threads(1)
@pytest.mark.parametrize('kind',METHODS)
def test_range_prefix_and_update(kind):
    torch.manual_seed(226)
    m=CopyHead(kind)
    x=batch(128,56)
    y=m(x)
    assert y.shape==(8,128,8)
    torch.testing.assert_close(y[:,:64],m(x[:,:64]),rtol=1e-5,atol=1e-6)
    y.sum().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in m.parameters())
    if kind=='table':
        with pytest.raises(IndexError):m(batch(129,56))
    else:assert m(batch(256,56)).shape==(8,256,8)
def test_position():
    r=CopyHead('rope')
    x=torch.randn(1,5,16)
    torch.testing.assert_close(x.norm(dim=-1),rotate(x,r.prepare(5)).norm(dim=-1))
    assert CopyHead('alibi').prepare(4)[3,1]==-.5
    assert CopyHead('sine').prepare(3)[0].tolist()==[0.,1.]*8
    with pytest.raises(ValueError):CopyHead('rope',width=7)
    with pytest.raises(ValueError):r(torch.empty(1,0,dtype=torch.long))
    with pytest.raises(IndexError):r(torch.tensor([[8]]))
@pytest.mark.parametrize('kind',METHODS)
def test_reenter_training(kind):
    model=CopyHead(kind)
    with pytest.raises(ValueError): model([1,2])
    x=batch(3,17)
    with torch.inference_mode(): model(x)
    model.train()
    model(x).sum().backward()
    assert model.qkv.weight.grad.isfinite().all()
