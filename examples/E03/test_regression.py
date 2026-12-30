import pytest, torch
from solution import SafeConfigModifier, PositionEmbeddingAdapter

@pytest.mark.parametrize("data,why",[
    ({"type":"invalid","factor":2},"Unsupported"),
    ({"type":"linear"},"must contain .factor."),
    ({"type":"ntk","factor":float("nan")},"positive"),
    ({"type":"ntk","factor":float("inf")},"positive"),
    ({"type":"linear","factor":True},"positive")])
def test_invalid_rope_scaling(tmp_path,data,why):
    f=tmp_path/"config.json"
    f.write_text("{}")
    m=SafeConfigModifier(str(f))
    with pytest.raises(ValueError,match=why):m.modify_rope_scaling(data)
    assert m.get_config()=={}

def test_position_shrink():
    x=torch.arange(20.).view(5,4)
    y,_=PositionEmbeddingAdapter("extrapolate").adapt(x,torch.Size([3,4]))
    torch.testing.assert_close(y,x[:3])

def test_hidden_width_is_not_vocabulary_growth(tmp_path):
    from solution import SafeWeightLoader
    f=tmp_path/'model.pt'
    torch.save({'mlp.weight': torch.ones(8,4)}, f)
    args=(str(f),dict(hidden_size=6),dict(hidden_size=4))
    with pytest.raises(RuntimeError,match='Shape mismatch'):
        SafeWeightLoader(*args).load_weights()
    weights,meta=SafeWeightLoader(*args,strict=False).load_weights()
    assert not weights and meta.unexpected==['mlp.weight']
