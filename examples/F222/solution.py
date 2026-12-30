import math
import torch


def diffuse(x0, betas, seed):
    rng = torch.Generator().manual_seed(seed)
    frames = [x0.clone()]
    for beta in betas:
        if not 0 <= beta < 1:
            raise ValueError("beta must lie in [0,1)")
        noise = torch.randn(x0.shape, generator=rng, dtype=x0.dtype)
        x = math.sqrt(1 - beta) * frames[-1] + math.sqrt(beta) * noise
        frames.append(x)
    return torch.stack(frames)


def snapshot(frames, steps):
    # Shared display range, only for rendering.
    strip = torch.cat([frames[t] for t in steps], dim=1)
    return ((strip.clamp(-1, 1) + 1) * 127.5).round().byte()


def save_pgm(pixels, path):
    # 8-bit grayscale image, no external graphics library needed.
    height, width = pixels.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
        f.write(bytes(pixels.flatten().tolist()))
