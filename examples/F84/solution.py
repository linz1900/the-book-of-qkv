import math
import torch


def rope(x, positions, base=10000.0):
    # x is [T, D] or [B, H, T, D]. All heads share the T positions.
    t, d = x.shape[-2:]
    if d == 0 or d % 2:
        raise ValueError("expected an even, positive head width")
    pos = torch.as_tensor(positions, device=x.device, dtype=torch.float64)
    if pos.shape != (t,):
        raise ValueError("one position per token")
    pair = torch.arange(d // 2, device=x.device, dtype=torch.float64)
    freq = base ** (-2 * pair / d)
    angles = pos[:, None] * freq[None, :]
    c, s = angles.cos(), angles.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((a * c - b * s, a * s + b * c), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def score(q, k, m, n):
    qr = rope(q[None], [m])[0]
    kr = rope(k[None], [n])[0]
    return torch.dot(qr, kr).item()
