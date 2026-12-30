import torch
from torch.nn.functional import softplus


def trial(beta, start=2.0, lr=0.2):
    logits = torch.tensor(
        [start, 0.0], dtype=torch.float64, requires_grad=True
    )
    ref = torch.zeros_like(logits).log_softmax(0)
    gains = logits.log_softmax(0) - ref
    margin = gains[0] - gains[1]
    loss = softplus(-beta * margin)
    dm, dz = torch.autograd.grad(loss, (margin, logits))
    new_logits = logits.detach() - lr * dz
    return loss.item(), abs(dm.item()), new_logits.softmax(0)[0].item()
