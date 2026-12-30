import torch
from torch import nn


def audit(freeze):
    torch.manual_seed(12)
    net = nn.Sequential(
        nn.Linear(4, 3, bias=False), nn.Linear(3, 2, bias=False)
    ).float()
    net[0].requires_grad_(not freeze)
    params = list(net.parameters())
    opt = torch.optim.Adam([p for p in params if p.requires_grad])
    initial = net[0].weight.detach().clone()
    net(torch.eye(4)).square().mean().backward()
    opt.step()

    def size(tensors):
        return sum(
            t.numel() * t.element_size()
            for t in tensors
            if torch.is_tensor(t)
        )

    states = [t for v in opt.state.values() for t in v.values()]
    return (
        size(params),
        size(p.grad for p in params),
        size(states),
        torch.equal(initial, net[0].weight),
    )
