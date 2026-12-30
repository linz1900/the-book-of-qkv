import torch


def contributions(scores, values):
    weights = scores.softmax(-1)
    terms = weights[:, None] * values
    return terms, terms.norm(dim=-1), terms.sum(0)
