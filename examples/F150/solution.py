import torch
from torch.nn.functional import softplus


def loss_for(logp, reference, beta):
    diff = logp - reference
    return softplus(-beta * (diff[0] - diff[1]))


def first_step(beta, lr):
    logits = torch.zeros(2, requires_grad=True)
    logp = logits.log_softmax(0)
    reference = logp.detach().clone()
    loss = loss_for(logp, reference, beta)
    g_logp, g_logits = torch.autograd.grad(loss, (logp, logits))
    updated = logits.detach() - lr * g_logits
    later = loss_for(updated.log_softmax(0), reference, beta)
    return loss.item(), g_logp, updated.softmax(0), later.item()
