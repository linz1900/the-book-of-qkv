import torch


def stripe_epsilon(x, a):
    # Equal prior on two opposite 2x2 images.
    stripe = x.new_tensor([1.0, -1.0, 1.0, -1.0])
    candidates = torch.stack([stripe, -stripe])
    diff = x[:, None, :] - a.sqrt() * candidates
    scores = -diff.square().sum(-1) / (2 * (1 - a))
    clean_mean = scores.softmax(1) @ candidates
    return (x - a.sqrt() * clean_mean) / (1 - a).sqrt()


def reverse(x, t, abar, noise, predict):
    if not 1 <= t < len(abar):
        raise ValueError("step outside schedule")
    a, prev = abar[t], abar[t - 1]
    alpha = a / prev
    beta = 1 - alpha
    eps = predict(x, a)
    mean = (x - beta * eps / (1 - a).sqrt()) / alpha.sqrt()
    if t == 1:
        return mean
    variance = beta * (1 - prev) / (1 - a)
    return mean + variance.sqrt() * noise


def sample(abar, seed, predict):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 4, generator=rng)
    for t in range(len(abar) - 1, 0, -1):
        noise = torch.randn(x.shape, generator=rng) if t > 1 else None
        x = reverse(x, t, abar, noise, predict)
    return x.view(-1, 2, 2)
