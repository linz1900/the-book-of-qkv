import pytest
import torch
from solution import *

def test_weighted_subsets_keep_identity():
    model = MultiModalityAdapterModel({"x":2,"y":2,"z":2},8,1,2,"weighted")
    with torch.no_grad():
        model.fusion_weights.copy_(torch.tensor([1.,2.,3.]).log())
    x = torch.ones(1,2,8)
    z = torch.full((1,1,8),5.)
    out = model.fuse_modalities({"z":z,"x":x})
    torch.testing.assert_close(out,torch.full((1,8),4.))
    torch.testing.assert_close(out,model.fuse_modalities({"x":x,"z":z}))
    torch.testing.assert_close(model.fuse_modalities({"y":x}), x.mean(1))


def test_mixed_rows_and_gradients():
    layer = ModalitySpecificAdapterLayer(4,["img","aud"],2)
    assert not any(p.requires_grad for p in layer.backbone.parameters())
    with torch.no_grad():
        layer.adapters["img"].lora_B.fill_(1.)
        layer.adapters["aud"].lora_B.fill_(-1.)
    names = ["img","aud","img"]
    x = torch.randn(3,2,4)
    out = layer(x,names)
    expected = torch.cat([layer(x[i:i+1], m) for i,m in enumerate(names)])
    torch.testing.assert_close(out,expected)
    out.sum().backward()
    assert all(p.grad is not None for p in layer.adapters.parameters())
    assert all(p.grad is None for p in layer.backbone.parameters())


def test_mixed_model_can_omit_modalities():
    model = MultiModalityAdapterModel({"i":2,"a":3},8,1,2,"weighted")
    i = torch.randn(1,4,2)
    a = torch.randn(1,5,3)
    out = model.forward_mixed([{"a":a},{"a":a,"i":i}])
    torch.testing.assert_close(out[0], model({"a":a}))
    torch.testing.assert_close(out[1], model({"i":i,"a":a}))


def test_rank_zero():
    with pytest.raises(ValueError):
        LoRAAdapter(4,4,0)


def test_which_parameters_are_frozen_at_construction():
    model = MultiModalityAdapterModel({"i":2, "a":3}, 8, 2, 2, "weighted")
    for layer in model.adapter_layers:
        assert all(not p.requires_grad for p in layer.backbone.parameters())
    chosen = {id(p) for p in model.get_adapter_parameters()}
    assert chosen == {id(p) for layer in model.adapter_layers for p in layer.adapters.parameters()}
    assert all(id(p) not in chosen and p.requires_grad for p in model.input_projs.parameters())
    assert id(model.fusion_weights) not in chosen
