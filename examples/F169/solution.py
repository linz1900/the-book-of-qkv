import torch


def one_group(reward):
    r = torch.tensor(reward, dtype=torch.float64)
    sd = r.std(correction=0)
    if sd == 0:
        raise ValueError("this check needs unequal rewards")
    adv = (r - r.mean()) / sd
    z = torch.zeros_like(r, requires_grad=True)
    old = z.detach().log_softmax(0)

    def gain(logits):
        ratio = (logits.log_softmax(0) - old).exp()
        return torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()

    initial = gain(z)
    (grad,) = torch.autograd.grad(-initial, z)
    updated = (z.detach() - grad).requires_grad_()
    replay = gain(updated)
    (later_grad,) = torch.autograd.grad(-replay, updated)
    return (
        initial.item(),
        grad,
        updated.detach().softmax(0),
        replay.item(),
        later_grad,
    )
