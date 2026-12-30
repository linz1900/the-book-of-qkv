import torch
from solution import classifier_free_guidance_sampling as sample


def test_extreme_finite_endpoints(monkeypatch):
    observed = []

    def draw(probs, num_samples):
        observed.append(probs.clone())
        return probs.argmax(-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", draw)
    c = torch.tensor([[0., 1., 3.]])
    u = torch.full_like(c, 1e20)
    assert sample(c, u, 1., 1, top_k=1).item() == 2
    u = torch.tensor([[3e38, 0., 0.]])
    assert sample(-u, u, 0., 1, top_k=1).item() == 0
    torch.testing.assert_close(torch.cat(observed), torch.tensor([[0., 0., 1.], [1., 0., 0.]]))


def test_common_offset_at_weight_two():
    c = torch.tensor([[0., 1., 3.]])
    u = torch.full_like(c, 1e20)
    assert sample(c, u, 2., 1, top_k=1).item() == 2
