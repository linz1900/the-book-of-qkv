import torch


def copies(x):
    return x.clone(), x.detach(), x.detach().clone()


x = torch.tensor([3.0], requires_grad=True)
a, b, c = copies(x)
