from io import BytesIO
import torch
import torch.nn.functional as F
from torch.utils.benchmark import Timer


def ids(text):
    return torch.tensor(["abcdefgh".index(c) for c in text])


def fit(text):
    tokens = ids(text)
    pairs = 8 * tokens[:-1] + tokens[1:]
    counts = torch.bincount(pairs, minlength=64).reshape(8, 8)
    return (counts.float() + 0.5).log().log_softmax(1)


def pack(w, fraction):
    groups = w.reshape(-1, 4)
    steps = groups.abs().amax(1, keepdim=True).clamp_min(1e-8) * fraction / 7
    codes = ((groups / steps).round().clamp(-7, 7) + 8).to(torch.uint8)
    return codes[:, ::2] | (codes[:, 1::2] << 4), steps


def unpack(packed, steps):
    pair = torch.stack([packed & 15, packed >> 4], dim=-1)
    codes = pair.reshape(-1, 4).float() - 8
    return (codes * steps).reshape(8, 8)


def evaluate(payload, tokens):
    def forward():
        weights = unpack(*payload) if len(payload) == 2 else payload[0]
        return weights[tokens[:-1]]

    ppl = F.cross_entropy(forward(), tokens[1:]).exp().item()
    buf = BytesIO()
    torch.save(payload, buf)
    raw = sum(t.numel() * t.element_size() for t in payload)
    run = Timer("f()", globals={"f": forward}, num_threads=1)
    us = run.blocked_autorange(min_run_time=0.08).median * 1e6
    return dict(payload=raw, file=buf.tell(), ppl=ppl, batch_us=us)
