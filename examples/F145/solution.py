import torch
from torch.nn.functional import softplus


def pair_loss(scores):
    chosen, rejected = scores.unbind(-1)
    return softplus(rejected - chosen).mean()


def update(scores, lr):
    start = scores.detach().clone().requires_grad_()
    (grad,) = torch.autograd.grad(pair_loss(start), start)
    return scores.detach() - lr * grad, grad
