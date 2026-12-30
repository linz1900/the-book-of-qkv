import torch
from solution import MultiModalityAdapterModel


def test_second_backward_reaches_first_factor():
    model = MultiModalityAdapterModel({"img": 2, "aud": 2}, 2, 1, 1, "average")
    layer = model.adapter_layers[0]
    img = layer.adapters["img"]
    with torch.no_grad():
        img.lora_A.copy_(torch.tensor([[3.], [0.]]))
    untouched = [*layer.backbone.parameters(), *layer.adapters["aud"].parameters()]
    saved = [p.detach().clone() for p in untouched]
    opt = torch.optim.SGD(model.get_adapter_parameters(), lr=.25)
    x = torch.tensor([[2., 0.]])
    before = layer(x, "img")[0, 0]
    before.backward()
    assert img.lora_B.grad.tolist() == [[6., 0.]]
    assert img.lora_A.grad.count_nonzero() == 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    after = layer(x, "img")[0, 0]
    torch.testing.assert_close(after, before - 9)
    after.backward()
    assert img.lora_A.grad.tolist() == [[-3.], [0.]]
    opt.step()
    assert img.lora_A[0].item() == 3.75
    for p, original in zip(untouched, saved):
        assert p.grad is None and torch.equal(p, original)
