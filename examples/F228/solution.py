import torch
import torch.nn.functional as F


def distill_grad(student, teacher, temp, correct):
    if temp <= 0:
        raise ValueError("temperature must be positive")
    z = student.detach().clone().requires_grad_()
    target = (teacher.detach() / temp).softmax(-1)
    logp = (z / temp).log_softmax(-1)
    kl = F.kl_div(logp, target, reduction="batchmean")
    loss = kl * temp**2 if correct else kl
    return torch.autograd.grad(loss, z)[0]
