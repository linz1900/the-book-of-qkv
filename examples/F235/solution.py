import torch

table = {
    "sun": 1.0,
    "rain": -0.6,
    "day": 0.8,
    "gain": 0.4,
    "loss": -5.0,
    "debt": -4.0,
}


def activations(text):
    return torch.tensor([table[token] for token in text.split()])


def calibrate(text):
    peak = activations(text).abs().max().item()
    return peak / 127 if peak else 1.0


def evaluate(x, scale):
    if scale <= 0:
        raise ValueError("scale must be positive")
    clipped = (x.abs() > 127 * scale).sum().item()
    codes = (x / scale).round().clamp(-127, 127).to(torch.int8)
    y = codes.float() * scale
    return y, clipped, (x - y).square().mean().item()
