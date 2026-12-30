import copy
import torch
from torch import nn


class Stack(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.enter = nn.Linear(3, 4)
        block = nn.TransformerEncoderLayer(
            4, 2, 8, dropout=0.0, batch_first=True, norm_first=True
        )
        self.blocks = nn.ModuleList(
            block if shared else copy.deepcopy(block) for _ in range(3)
        )
        self.read = nn.Linear(4, 2)

    def forward(self, x):
        h = self.enter(x)
        for block in self.blocks:
            h = block(h)
        return self.read(h)


def inspect(model, x):
    calls = []

    def record(module, args, output):
        calls.append(id(module))

    # modules() visits each distinct module once.
    hooks = [
        m.register_forward_hook(record)
        for m in model.modules()
        if isinstance(m, nn.TransformerEncoderLayer)
    ]
    try:
        y = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return y, sum(p.numel() for p in model.parameters()), calls
