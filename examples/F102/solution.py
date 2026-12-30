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


@torch.inference_mode()
def cached_step(model, ids, cache=None):
    # Same-length unpadded sequences. One (K, V) pair per block.
    blocks = model.decoder.blocks
    b, t = ids.shape
    if cache is not None and len(cache) != len(blocks):
        raise ValueError("need one cache per layer")
    start = 0 if cache is None else cache[0][0].size(2)
    end = start + t
    if t == 0 or end > model.pos.num_embeddings:
        raise ValueError("invalid suffix length")
    pos = torch.arange(start, end, device=ids.device)
    future = torch.arange(end, device=ids.device) > pos[:, None]
    x = model.token(ids) + model.pos(pos)
    updated = []
    for i, block in enumerate(blocks):
        a = block.attn
        q, k, v = a.split(block.norm1(x))
        if cache is not None:
            old_k, old_v = cache[i]
            if old_k.size(2) != start or old_v.shape != old_k.shape:
                raise ValueError("inconsistent history")
            k = torch.cat([old_k, k], dim=2)
            v = torch.cat([old_v, v], dim=2)
        updated.append((k, v))
        scores = (q @ k.transpose(-1, -2)) / q.size(-1) ** 0.5
        w = scores.masked_fill(future, -torch.inf).softmax(-1)
        joined = (w @ v).transpose(1, 2).reshape_as(x)
        x = x + a.out(joined)
        x = x + block.ff(block.norm2(x))
    return F.linear(model.norm(x), model.token.weight), updated
