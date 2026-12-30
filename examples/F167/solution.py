import torch


def tied_group(beta, ref):
    z = torch.zeros(2, requires_grad=True)
    sampled = torch.tensor([0, 1])
    reward = torch.ones(2)
    adv = (reward - reward.mean()) / (reward.std(correction=0) + 1e-6)
    logp = z.log_softmax(0)[sampled]
    old = logp.detach().clone()
    ratio = (logp - old).exp()
    gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    x = torch.tensor(ref).log()[sampled] - logp
    penalty = x.expm1() - x
    loss = (beta * penalty - gain).mean()
    (grad,) = torch.autograd.grad(loss, z)
    return adv, penalty.detach(), grad
