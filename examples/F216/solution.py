import math
import torch


def rsample(mu, logvar, eps=None):
    if eps is None:
        eps = torch.randn_like(mu)
    if mu.shape != logvar.shape or eps.shape != mu.shape:
        raise ValueError("one scale and noise per latent coordinate")
    return mu + torch.exp(0.5 * logvar) * eps
