import torch
from torch.nn.functional import embedding


def embed(ids, words, positions, offset=0):
    if words.shape[1] != positions.shape[1]:
        raise ValueError("feature widths must match")
    t = ids.size(-1)
    if offset < 0 or offset + t > len(positions):
        raise ValueError("position outside learned table")
    pos = torch.arange(offset, offset + t, device=ids.device)
    return embedding(ids, words) + embedding(pos, positions)
