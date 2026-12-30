import torch
from torch.nn import init


def trace(kind, activation):
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(512, 64, generator=rng)
    weight_var, output_var = [], []
    for width in (128, 128, 128, 128):
        w = torch.empty(width, x.size(1))
        if kind == "xavier":
            init.xavier_normal_(w, generator=rng)
        elif kind == "kaiming":
            init.kaiming_normal_(
                w, mode="fan_in", nonlinearity="relu", generator=rng
            )
        else:
            raise ValueError(kind)
        x = activation(x @ w.T)
        weight_var.append(w.var().item())
        output_var.append(x.var().item())
    return weight_var, output_var


wx, vx = trace("xavier", torch.relu)
wk, vk = trace("kaiming", torch.relu)
print(vx, vk, trace("xavier", torch.tanh)[1])
