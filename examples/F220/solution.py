import torch
import torch.nn.functional as F


def alternate(g, d, opt_g, opt_d, real, z):
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)
    fake = g(z)
    loss_d = F.softplus(-d(real)).mean() + F.softplus(d(fake.detach())).mean()
    loss_d.backward()
    d_phase = (g.weight.grad is None, d.weight.grad.norm().item())
    opt_d.step()

    opt_d.zero_grad(set_to_none=True)
    d.requires_grad_(False)
    try:
        loss_g = F.softplus(-d(fake)).mean()
        loss_g.backward()
        g_phase = (d.weight.grad is None, g.weight.grad.norm().item())
        opt_g.step()
    finally:
        d.requires_grad_(True)
    return d_phase, g_phase
