import torch
from torch import nn
import torch.nn.functional as F

centers = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])


def coverage(points, radius=0.4, minimum=5):
    if radius <= 0 or minimum < 1 or not len(points):
        raise ValueError("invalid coverage settings")
    distance, nearest = torch.cdist(points, centers).min(dim=1)
    hit = distance <= radius
    counts = torch.bincount(nearest[hit], minlength=len(centers))
    return counts.tolist(), int((counts >= minimum).sum()), int((~hit).sum())


def train(steps=200):
    torch.manual_seed(3)
    g = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, 2))
    d = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, 1))
    dg = torch.optim.Adam(g.parameters(), lr=0.004, betas=(0.5, 0.99))
    dd = torch.optim.Adam(d.parameters(), lr=0.004, betas=(0.5, 0.99))
    for _ in range(steps):
        real = centers[torch.randint(4, (64,))] + 0.08 * torch.randn(64, 2)
        fake = g(torch.randn(64, 2))
        dd.zero_grad()
        (
            F.softplus(-d(real)) + F.softplus(d(fake.detach()))
        ).mean().backward()
        dd.step()
        dg.zero_grad()
        d.requires_grad_(False)
        F.softplus(-d(fake)).mean().backward()
        dg.step()
        d.requires_grad_(True)
    with torch.no_grad():
        return g(torch.randn(1000, 2))
