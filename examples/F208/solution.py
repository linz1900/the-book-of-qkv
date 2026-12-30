import torch
from torch import nn


class MaskedImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(1, 4)
        self.mask = nn.Parameter(torch.zeros(1, 4))
        self.pos = nn.Parameter(0.02 * torch.randn(4, 4))
        self.decode = nn.Sequential(
            nn.Linear(16, 12), nn.GELU(), nn.Linear(12, 4)
        )

    def forward(self, image, order, ratio):
        keep = int(4 * (1 - ratio))
        if not 0 < keep < 4 or sorted(order.tolist()) != list(range(4)):
            raise ValueError("need a permutation and a nontrivial mask")
        visible, hidden = order[:keep], order[keep:]
        z = self.encode(image[visible, None])
        seq = torch.cat([z, self.mask.expand(len(hidden), -1)])
        restored = seq[order.argsort()] + self.pos
        pred = self.decode(restored.flatten())
        loss = (pred[hidden] - image[hidden]).square().mean()
        return pred, loss, hidden
