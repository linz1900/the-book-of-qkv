import torch


def shaped(behavior, reference, score, beta):
    if (
        beta < 0
        or behavior.ndim != 1
        or not behavior.numel()
        or behavior.shape != reference.shape
    ):
        raise ValueError("bad coefficient or trajectory")
    # One unpadded trajectory, selected-action probabilities only.
    for p in (behavior, reference):
        if not ((p > 0) & (p <= 1)).all():
            raise ValueError("each probability must be in (0, 1]")
    d = behavior.detach().log() - reference.detach().log()
    rewards = -beta * d
    rewards[-1] += score
    returns = rewards.flip(0).cumsum(0).flip(0)
    return rewards, returns
