import torch


def make_views(images, seed):
    if images.ndim != 3 or not len(images):
        raise ValueError("expected a nonempty [N,H,W] CPU batch")
    rng = torch.Generator().manual_seed(seed)
    ids = torch.arange(len(images)).repeat(2)
    x = images[ids]
    shape = (len(ids), 1, 1)
    flip = torch.rand(shape, generator=rng) < 0.5
    gain = 0.8 + 0.4 * torch.rand(shape, generator=rng)
    views = torch.where(flip, x.flip(-1), x) * gain
    perm = torch.randperm(len(ids), generator=rng)
    return views[perm], ids[perm]


def partners(ids):
    mask = ids[:, None].eq(ids[None, :])
    mask.fill_diagonal_(False)
    if not (mask.sum(1) == 1).all():
        raise ValueError("exactly two views required per source")
    return mask.long().argmax(1)
