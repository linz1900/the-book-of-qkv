"""Two blocks, two heads, eleven tokens. Run with Python 3.10+ and PyTorch 2.2+ on CPU.

python tiny_transformer.py              # fit the toy training set and run the checks
python tiny_transformer.py --export     # also save the traces used by the chapter
python tiny_transformer.py --load       # read the chapter's exact parameters from model.json

Token strings and punctuation are separated by spaces. This is supervised memorization
of six examples, not an English language model.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

VOCAB = ["?", "I", "like", "tea", ".", "We", "too", "milk", "enjoy", "coffee", "!"]
D, HEADS, WIDTH = 8, 2, 4
SENTENCES = [
    f"{who} {words} {end}"
    for who, end in [("I", "."), ("We", "too")]
    for words in ["like tea", "like milk", "enjoy coffee"]
]
ROOT = Path(__file__).resolve().parent


def ids(sentence):
    return [VOCAB.index(w) for w in sentence.split()]


def rope(x):
    # x[b, h, t, 2*j : 2*j+2] rotates by t * 10000**(-2*j / WIDTH).
    frequency = 10000.0 ** (-torch.arange(0, WIDTH, 2, dtype=x.dtype) / WIDTH)
    theta = torch.arange(x.size(-2), dtype=x.dtype)[:, None] * frequency
    re, im = x[..., 0::2], x[..., 1::2]
    return torch.stack((re * theta.cos() - im * theta.sin(),
                        re * theta.sin() + im * theta.cos()), -1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(D))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.gain


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(), RMSNorm()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.gate = nn.Linear(D, 16, bias=False)
        self.up = nn.Linear(D, 16, bias=False)
        self.down = nn.Linear(16, D, bias=False)

    def forward(self, x, traces=None):
        b, t, d = x.shape
        packed = self.qkv(self.n1(x)).reshape(b, t, 3, HEADS, WIDTH)
        q0, k0, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rope(q0), rope(k0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(WIDTH)
        # No padding in this data. Every position can see at least its own key.
        future = torch.ones(t, t, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        heads = weights @ v
        u = x + self.out(heads.transpose(1, 2).reshape(b, t, d))
        z = self.n2(u)
        h = u + self.down(F.silu(self.gate(z)) * self.up(z))
        if traces is not None:
            traces.append({name: value[0].detach().tolist() for name, value in
                           dict(q=q, k=k, v=v, scores=scores, weights=weights,
                                heads=heads, u=u, h=h).items()})
        return h


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), D)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = RMSNorm()
        self.read = nn.Linear(D, len(VOCAB), bias=False)

    def forward(self, indices, traces=None):
        x = self.embed(indices)
        for block in self.blocks:
            x = block(x, traces)
        return self.read(self.norm(x))


def train(model):
    batch = torch.tensor([ids(s) for s in SENTENCES])
    opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.01)
    for _ in range(180):
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print(f"Mean token loss before the final update: {loss.item():.6f}")


@torch.no_grad()
def check_and_trace(model):
    model.eval()
    for sentence in SENTENCES:
        *prefix, label = ids(sentence)
        assert model(torch.tensor([prefix]))[0, -1].argmax().item() == label
    records = []
    for prefix in ["I like tea", "We like tea"]:
        x = torch.tensor([ids(prefix)])
        traces = []
        logits = model(x, traces)
        assert logits.shape == (1, 3, 11)
        for n in range(1, 4):
            torch.testing.assert_close(model(x[:, :n]), logits[:, :n], atol=1e-5, rtol=1e-4)
        changed = x.clone()
        changed[0, 2] = VOCAB.index("milk")
        torch.testing.assert_close(model(changed)[:, :2], logits[:, :2])
        for state in traces:
            w = torch.tensor(state["weights"])
            assert w.shape == (2, 3, 3)
            assert not w.triu(1).count_nonzero()
            torch.testing.assert_close(w.sum(-1), torch.ones(2, 3))
            q, k, v = [torch.tensor(state[key]) for key in ("q", "k", "v")]
            torch.testing.assert_close(F.scaled_dot_product_attention(q, k, v, is_causal=True),
                                       torch.tensor(state["heads"]))
        records.append(dict(tokens=prefix.split(), layers=traces, ids=x[0].tolist(),
                            embedding=model.embed(x)[0].tolist(), logits=logits[0].tolist()))
        p = logits[0, -1].softmax(-1)
        print(prefix, "->", VOCAB[int(p.argmax())], round(float(p.max()), 5))
    assert records[0]["layers"][0]["q"][0][2] == records[1]["layers"][0]["q"][0][2]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Model()
    if args.load:
        data = json.loads((ROOT / "model.json").read_text())
        model.load_state_dict({k: torch.tensor(v) for k, v in data.items()})
    else:
        train(model)
    records = check_and_trace(model)
    print("Checks passed.", torch.__version__, sum(p.numel() for p in model.parameters()), "parameters")
    if args.export:
        payload = dict(records=records, sentences=SENTENCES, vocab=VOCAB)
        (ROOT / "traces.json").write_text(json.dumps(payload, allow_nan=False))
        (ROOT / "model.json").write_text(json.dumps({k: v.tolist() for k, v in model.state_dict().items()}))
