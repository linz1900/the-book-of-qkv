import torch


def readout(hidden, valid, weight):
    # hidden [batch, time, features], valid [batch, time]
    if hidden.ndim != 3 or hidden.shape[:2] != valid.shape:
        raise ValueError("shape mismatch")
    if valid.dtype != torch.bool or not valid.any(1).all():
        raise ValueError("need a boolean mask and a real token per row")
    batch, time = valid.shape
    pos = torch.arange(time, device=hidden.device).expand(batch, -1)
    last = pos.masked_fill(~valid, -1).amax(1)
    rows = torch.arange(batch, device=hidden.device)
    return hidden[rows, last] @ weight
