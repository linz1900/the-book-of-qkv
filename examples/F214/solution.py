import torch


def images(bright, texture):
    pattern = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.double)
    return torch.stack(
        [
            0.5 + i * bright + j * texture * pattern
            for i in (-1, 1)
            for j in (-1, 1)
        ]
    )


def compress(x, width):
    if not 0 <= width <= min(x.shape):
        raise ValueError("invalid bottleneck width")
    mean = x.mean(0)
    _, _, axes = torch.linalg.svd(x - mean, full_matrices=False)
    encoder = axes[:width].T
    latent = (x - mean) @ encoder
    return mean + latent @ encoder.T
