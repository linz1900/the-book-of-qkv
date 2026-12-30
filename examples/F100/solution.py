import torch
from torch import nn
import torch.nn.functional as F


class CausalAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if heads < 1 or width < 1 or width % heads:
            raise ValueError("invalid head geometry")
        self.h = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def split(self, x):
        b, t, d = x.shape
        parts = self.qkv(x).chunk(3, dim=-1)
        return tuple(
            p.reshape(b, t, self.h, d // self.h).transpose(1, 2)
            for p in parts
        )

    def attend(self, x):
        q, k, v = self.split(x)
        scores = (q @ k.transpose(-1, -2)) / q.size(-1) ** 0.5
        t = x.size(1)
        future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        return weights @ v

    def forward(self, x):
        joined = self.attend(x).transpose(1, 2).reshape_as(x)
        return self.out(joined)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = CausalAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        u = x + self.attn(self.norm1(x))
        return u + self.ff(self.norm2(u))


class Decoder(nn.Module):
    def __init__(self, width, heads, layers):
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(width, heads) for _ in range(layers)
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def head_size(vocab, context, width, heads, layers):
    for n in (vocab, context, width, heads, layers):
        if type(n) is not int or n < 1:
            raise ValueError("dimensions must be positive integers")
    if width % heads:
        raise ValueError("width must be divisible by heads")
    return width // heads


cpu = dict(vocab=9, context=8, width=16, heads=2, layers=2)
trial_8gb = dict(vocab=4096, context=256, width=256, heads=8, layers=4)


def encode(text, alphabet):
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("duplicate characters")
    return [alphabet.index(c) for c in text]


class TinyGPT(nn.Module):
    def __init__(self, vocab, context, width, heads, layers):
        super().__init__()
        head_size(vocab, context, width, heads, layers)
        self.token = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(context, width)
        self.decoder = Decoder(width, heads, layers)
        self.norm = nn.LayerNorm(width)

    def forward(self, ids):
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.pos.num_embeddings:
            raise ValueError(
                "expected a nonempty in-context batch of sequences"
            )
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.pos(positions)
        return F.linear(self.norm(self.decoder(x)), self.token.weight)


def last_valid(logits, mask):
    if mask.shape != logits.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("expected a boolean mask per position")
    lengths = mask.sum(dim=1)
    cols = torch.arange(mask.size(1), device=mask.device)
    if (lengths == 0).any() or not torch.equal(mask, cols < lengths[:, None]):
        raise ValueError("expected nonempty, right-padded prefixes")
    rows = torch.arange(len(mask), device=mask.device)
    return logits[rows, lengths - 1]
