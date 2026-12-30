import torch
import torch.nn.functional as F


def tag_loss(scores, targets, positive=None):
    z = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    y = torch.as_tensor(targets, dtype=z.dtype)
    weight = None if positive is None else z.new_tensor(positive)
    terms = F.binary_cross_entropy_with_logits(
        z, y, pos_weight=weight, reduction="none"
    )
    (grad,) = torch.autograd.grad(terms.sum(), z)
    return terms.detach(), grad
