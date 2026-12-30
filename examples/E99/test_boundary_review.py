import torch
from solution import QueryReader


def test_large_half_precision_logits_with_padding():
    reader = QueryReader(1, 1, 1).half()
    with torch.no_grad():
        reader.key.weight.fill_(1.)
        reader.value.weight.fill_(1.)
        reader.query.fill_(300.)
    x = torch.tensor([[[300.], [float("nan")]]], dtype=torch.float16, requires_grad=True)
    out, weights = reader(x, torch.tensor([[True, False]]))
    assert out.item() == 300. and weights.tolist() == [[[1., 0.]]]
    out.sum().backward()
    assert x.grad.flatten().tolist() == [1., 0.]
    assert all(p.grad.isfinite().all() for p in reader.parameters())
