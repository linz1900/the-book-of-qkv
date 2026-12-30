import torch
from torch.nn.utils import clip_grad_norm_


def move(clip_each):
    gs = torch.tensor([[6.0, 8.0], [-1.2, -1.6]], dtype=torch.float64)
    ps = [torch.nn.Parameter(gs.new_tensor(0.0)) for _ in range(2)]
    opt = torch.optim.SGD(ps, lr=0.1)
    total = torch.zeros_like(gs[0])
    norms = []
    for g in gs:
        opt.zero_grad(set_to_none=True)
        (torch.stack(ps) @ g).backward()
        if clip_each:
            norms.append(clip_grad_norm_(ps, 1.0).item())
        total += torch.stack([p.grad for p in ps]) / len(gs)
    for p, a in zip(ps, total):
        p.grad = a.clone()
    if not clip_each:
        norms.append(clip_grad_norm_(ps, 1.0).item())
    opt.step()
    return torch.stack(ps).detach(), norms
