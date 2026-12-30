import torch
from torch import nn


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(1, 8, kernel_size=2, stride=2)
        self.cls = nn.Parameter(torch.zeros(1, 1, 8))
        self.pos = nn.Parameter(torch.randn(1, 5, 8) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            8, 2, 16, dropout=0.0, batch_first=True, norm_first=True
        )
        self.head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 3))

    def forward(self, image):
        if image.shape[1:] != (1, 4, 4):
            raise ValueError("expected [batch, 1, 4, 4]")
        tokens = self.patch(image).flatten(2).transpose(1, 2)
        cls = self.cls.expand(image.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1) + self.pos
        encoded = self.encoder(seq)
        return seq, encoded, self.head(encoded[:, 0])
