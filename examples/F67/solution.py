import torch
from torch.nn.functional import embedding


def relabel(table, ids, p):
    if not torch.equal(p.sort().values, torch.arange(len(table))):
        raise ValueError("expected an old-to-new permutation")
    new = torch.empty_like(table)
    new[p] = table
    return new, p[ids]
