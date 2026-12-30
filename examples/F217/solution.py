import torch
from torch import nn
import torch.nn.functional as F


def kl(mu, lv):
    return 0.5 * (mu.square() + lv.exp() - 1 - lv).sum(1)


def train_vae(beta):
    torch.manual_seed(3)
    enc, dec = nn.Linear(4, 2), nn.Linear(1, 4)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=0.04)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    batch = x.repeat(16, 1)
    for _ in range(200):
        mu, lv = enc(batch).chunk(2, dim=1)
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        bce = F.binary_cross_entropy_with_logits(
            dec(z), batch, reduction="none"
        ).sum(1)
        loss = (bce + beta * kl(mu, lv)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mu, lv = enc(x).chunk(2, dim=1)
        recon = dec(mu).sigmoid().view(2, 2, 2)
        prior = dec(torch.tensor([[-1.0], [1.0]])).sigmoid().view(2, 2, 2)
        return kl(mu, lv).mean().item(), recon, prior
