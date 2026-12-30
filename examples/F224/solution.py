import torch
from torch import nn


class TimeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.project = nn.Linear(8, 4)
        self.register_buffer("frequency", torch.logspace(0, -3, 4))

    def forward(self, image, steps):
        if steps.shape != (len(image),):
            raise ValueError("one step per image")
        angles = steps[:, None] * self.frequency[None, :]
        emb = torch.cat([angles.sin(), angles.cos()], dim=1)
        offsets = self.project(emb)[:, :, None, None]
        hidden = self.conv(image) + offsets
        return hidden, torch.nn.functional.silu(hidden)
