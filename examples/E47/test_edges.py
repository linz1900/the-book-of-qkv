import torch
from solution import train


def test_clip_joint_norm_after_unscale():
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=8.)
    batch = (torch.tensor([[.75]]), torch.tensor([[-2.]]))
    assert train(model, [batch], opt, scaler) == [(0, True, 8., 8.)]
    torch.testing.assert_close(model.weight, torch.tensor([[-.06]]))
    torch.testing.assert_close(model.bias, torch.tensor([-.08]))
    assert all(p.grad is None for p in model.parameters())
