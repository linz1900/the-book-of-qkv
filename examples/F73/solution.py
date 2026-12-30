import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def forward(self, x, blocked):
        z = self.norm1(x)
        update, _ = self.attn(z, z, z, attn_mask=blocked, need_weights=False)
        x = x + update
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, vocab=11, limit=16, d=8, heads=2, depth=2):
        super().__init__()
        self.words = nn.Embedding(vocab, d)
        self.positions = nn.Embedding(limit, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids, last_only=False):
        b, t = ids.shape
        if not 0 < t <= self.positions.num_embeddings:
            raise ValueError("invalid context length")
        pos = torch.arange(t, device=ids.device)
        blocked = pos[None, :] > pos[:, None]  # future key
        x = self.words(ids) + self.positions(pos)
        shapes = [tuple(ids.shape), tuple(x.shape)]
        for block in self.blocks:
            x = block(x, blocked)
            shapes.append(tuple(x.shape))
        h = self.norm(x)
        logits = self.head(h[:, -1:] if last_only else h)
        shapes.append(tuple(logits.shape))
        return logits, shapes
