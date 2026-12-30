import torch


def advantage_step(g, value):
    advantage = torch.as_tensor(g - value, dtype=torch.float32).detach()
    logits = torch.zeros(2, requires_grad=True)
    loss = -advantage * logits.log_softmax(0)[0]
    (grad,) = torch.autograd.grad(loss, logits)
    return advantage.item(), grad[0].item(), (-grad).softmax(0)[0].item()
