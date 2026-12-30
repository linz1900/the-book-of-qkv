from copy import deepcopy
import torch
import torch.nn.functional as F
from torch import nn


def step(student, teacher, x, labels, alpha, temp=2.0):
    if not 0 <= alpha <= 1 or temp <= 0:
        raise ValueError("invalid mixing weight or temperature")
    teacher.eval().requires_grad_(False)
    student.train()
    opt = torch.optim.SGD(student.parameters(), lr=0.1)
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        target = (teacher(x) / temp).softmax(-1)
    z = student(x)
    hard = F.cross_entropy(z, labels)
    soft = F.kl_div((z / temp).log_softmax(-1), target, reduction="batchmean")
    loss = (1 - alpha) * hard + alpha * temp**2 * soft
    loss.backward()
    opt.step()
    return loss.item()
