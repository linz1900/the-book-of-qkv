import torch
from torch.nn import functional as F


def trace(device, enabled):
    low = torch.bfloat16 if device == "cpu" else torch.float16
    x = torch.eye(3, device=device)
    labels = torch.tensor([0, 1, 0], device=device)
    layer = torch.nn.Linear(3, 2, device=device, dtype=torch.float32)
    with torch.autocast(device, dtype=low, enabled=enabled):
        logits = layer(x)
        loss = F.cross_entropy(logits, labels)
    loss.backward()
    return dict(
        x=x.dtype,
        weight=layer.weight.dtype,
        logits=logits.dtype,
        labels=labels.dtype,
        loss=loss.dtype,
        grad=layer.weight.grad.dtype,
    )
