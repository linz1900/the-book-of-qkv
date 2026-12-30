import torch


def combine(x, matrices, ids, weights, order):
    # Each expert is a matrix. Evaluate the dispatched rows in a batch.
    token = torch.arange(len(x)).repeat_interleave(ids.size(1))[order]
    expert = ids.flatten()[order]
    weight = weights.flatten()[order]
    values = torch.bmm(x[token, None], matrices[expert]).squeeze(1)
    out = x.new_zeros(len(x), matrices.size(-1))
    return out.index_add_(0, token, values * weight[:, None])
