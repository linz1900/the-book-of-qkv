import torch


def penalized_steps(values, data_grad, lr=0.1, lam=0.2):
    w = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    data = (w * data_grad).sum()
    penalties = [0.0, lam * w.abs().sum(), 0.5 * lam * w.square().sum()]
    outputs = []
    for penalty in penalties:
        (grad,) = torch.autograd.grad(data + penalty, w, retain_graph=True)
        outputs.append(w.detach() - lr * grad)
    return outputs
