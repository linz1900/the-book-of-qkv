import torch
from torch import nn
import torch.nn.functional as F


def generator_step(slope):
    gen = nn.Linear(1, 1, bias=False)
    disc = nn.Linear(1, 1, bias=False)
    nn.init.constant_(gen.weight, -1.0)
    nn.init.constant_(disc.weight, slope)
    disc.requires_grad_(False)
    opt = torch.optim.SGD(gen.parameters(), lr=0.1)
    before = [m.weight.detach().clone() for m in (gen, disc)]
    fake = gen(torch.ones(1, 1))
    fake.retain_grad()
    logits = disc(fake)
    loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    opt.zero_grad()
    loss.backward()
    opt.step()
    return before, gen, disc, fake.grad
