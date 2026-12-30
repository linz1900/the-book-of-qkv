import torch
from torch import nn
import torch.nn.functional as F


def batch(n, rng, retention):
    t = torch.randint(1, len(retention) + 1, (n,), generator=rng)
    direction = torch.randint(2, (n, 1), generator=rng) * 2 - 1
    x0 = direction * torch.tensor([1.0, -1.0, 1.0, -1.0])
    eps = torch.randn(n, 4, generator=rng)
    a = retention[t - 1, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    features = torch.cat([xt, t[:, None] / len(retention)], 1)
    return features, eps, x0, a


def fit():
    torch.manual_seed(11)
    rng = torch.Generator().manual_seed(12)
    retention = (1 - torch.linspace(0.05, 0.3, 16)).cumprod(0)
    model = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 4))
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    val = batch(256, torch.Generator().manual_seed(42), retention)

    def evaluate():
        return F.mse_loss(model(val[0]), val[1]).item()

    before = evaluate()
    for _ in range(160):
        inputs, eps, _, _ = batch(64, rng, retention)
        opt.zero_grad()
        F.mse_loss(model(inputs), eps).backward()
        opt.step()
    return before, evaluate(), val
