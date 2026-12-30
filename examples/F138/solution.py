import torch
from torch import nn


class ToyQLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # Four entries from the NF4 table, indexed by local IDs 0..3.
        self.register_buffer(
            "levels", torch.tensor([-1.0, 0.0, 0.0795803, 1.0])
        )
        self.register_buffer(
            "codes", torch.tensor([[0, 1, 3], [1, 2, 3]], dtype=torch.uint8)
        )
        self.register_buffer("scale", torch.tensor(0.5))
        self.A = nn.Parameter(torch.tensor([[1.0, 0.0, 1.0]]))
        self.B = nn.Parameter(torch.tensor([[0.2], [0.3]]))

    def weight(self):
        return self.levels[self.codes.long()] * self.scale

    def forward(self, x):
        return x @ self.weight().T + (x @ self.A.T) @ self.B.T
