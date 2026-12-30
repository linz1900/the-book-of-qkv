import torch


def metrics(scores, expert_predictions, target):
    n = scores.size(1)
    ids = scores.argmax(-1)
    fractions = torch.bincount(ids, minlength=n).float() / len(ids)
    p = scores.softmax(-1).mean(0)
    aux = n * (fractions * p).sum()
    f = fractions[fractions > 0]
    bits = -(f * f.log2()).sum()
    task = (expert_predictions[ids] - target).square().mean()
    return fractions, bits, task, aux
