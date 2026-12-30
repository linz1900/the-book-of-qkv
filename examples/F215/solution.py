import torch


def encode(x):
    return 3 * (x[:, :, 0] - x[:, :, 1]).mean(1)


def decode(z):
    left = (0.5 + z / 6).clamp(0, 1)
    row = torch.stack([left, 1 - left], dim=1)
    return row[:, None, :].expand(-1, 2, -1)


def nearest_error(batch, data):
    diff = batch[:, None] - data[None]
    return diff.square().mean((-1, -2)).amin(1)
