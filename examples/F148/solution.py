import torch
from torch.nn.functional import softplus


def dpo(policy, reference, beta):
    # Each row is [chosen log probability, rejected log probability].
    if (
        policy.shape != reference.shape
        or policy.ndim != 2
        or policy.size(1) != 2
        or beta <= 0
    ):
        raise ValueError("expected matching pairs and a positive beta")
    gain = policy - reference.detach()
    z = beta * (gain[:, 0] - gain[:, 1])
    return softplus(-z).mean(), z.sigmoid()
