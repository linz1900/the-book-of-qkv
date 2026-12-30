import torch


def reinforce(logits, actions, returns, lr):
    z = logits.detach().clone().requires_grad_()
    chosen_logp = z.log_softmax(0)[actions]
    if chosen_logp.shape != returns.shape or not returns.numel():
        raise ValueError("one return per sampled action")
    loss = -(chosen_logp * returns.detach()).mean()
    (grad,) = torch.autograd.grad(loss, z)
    return grad, (z.detach() - lr * grad).softmax(0)
