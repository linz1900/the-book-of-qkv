import torch
import torch.nn.functional as F


def neighbors(vectors):
    z = F.normalize(vectors, dim=1)
    scores = z @ z.T
    scores.fill_diagonal_(-torch.inf)
    return scores.argmax(dim=1)


def snapshot(features):
    # Two shape features, then brightness.
    weights = features.new_tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    projected = F.linear(features.relu(), weights)
    saved = [x.detach().clone() for x in (features, projected)]
    return projected, saved
