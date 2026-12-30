import math
import torch


def safe_attention(q, k, v, allowed):
    logits = q @ k.T / math.sqrt(q.shape[-1])
    masked = logits.masked_fill(~allowed, -torch.inf)
    live = allowed.any(-1, keepdim=True)
    safe = torch.where(live, masked, torch.zeros_like(masked))
    weights = safe.softmax(-1).masked_fill(~allowed, 0.0)
    return weights, weights @ v
