import torch


def compare(betas, t, n=100000):
    b = torch.tensor(betas, dtype=torch.float64)
    if not 0 <= t <= len(b) or not ((b > 0) & (b < 1)).all():
        raise ValueError("invalid step or schedule")
    rng = torch.Generator().manual_seed(17)
    x0 = torch.full((n,), 2.0, dtype=b.dtype)

    def noise():
        return torch.randn(n, dtype=b.dtype, generator=rng)

    stepwise = x0
    for beta in b[:t]:
        stepwise = (1 - beta).sqrt() * stepwise + beta.sqrt() * noise()
    a = (1 - b[:t]).prod()
    direct = a.sqrt() * x0 + (1 - a).sqrt() * noise()
    expected = torch.stack([2 * a.sqrt(), 1 - a])

    def moments(x):
        return torch.stack([x.mean(), x.var(unbiased=False)])

    return expected, moments(stepwise), moments(direct)
