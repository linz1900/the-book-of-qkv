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


def batch(texts, alphabet):
    seqs = [
        torch.tensor(encode(s, alphabet), dtype=torch.long) for s in texts
    ]
    if not seqs or min(map(len, seqs)) < 2:
        raise ValueError("need a next character for each example")
    pad = nn.utils.rnn.pad_sequence
    x = pad([s[:-1] for s in seqs], batch_first=True, padding_value=0)
    y = pad([s[1:] for s in seqs], batch_first=True, padding_value=-100)
    return x, y


def fit(texts, alphabet, cfg, steps=50):
    if len(alphabet) != cfg["vocab"]:
        raise ValueError("vocabulary mismatch")
    torch.manual_seed(16)
    model = TinyGPT(**cfg).train()
    x, y = batch(texts, alphabet)
    count = int((y != -100).sum())
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    log = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        scores = model(x).transpose(1, 2)
        nll = F.cross_entropy(scores, y, ignore_index=-100, reduction="sum")
        loss = nll / count
        if step in (0, steps // 2, steps):
            log.append((step, count, loss.item()))
        if step == steps:
            break
        loss.backward()
        opt.step()
    return model.eval(), log


@torch.inference_mode()
def batch_greedy(model, ids, end_ids, pad, budget):
    if ids.ndim != 2 or ids.size(1) == 0 or budget < 0:
        raise ValueError("invalid batch or budget")
    model.eval()
    ends = torch.as_tensor(end_ids, device=ids.device)
    active = ~torch.isin(ids[:, -1], ends)
    lengths = torch.full_like(ids[:, 0], ids.size(1))
    for _ in range(budget):
        if not active.any():
            break
        picked = model(ids)[:, -1].argmax(-1)
        token = torch.where(active, picked, pad)
        ids = torch.cat((ids, token[:, None]), dim=1)
        lengths += active.long()
        active = active & ~torch.isin(token, ends)
    return ids, lengths, active
