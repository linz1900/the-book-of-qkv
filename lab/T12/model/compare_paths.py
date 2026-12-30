"""Compare two model interfaces on 'I like tea'. Run from the model directory.

The translator is trained from scratch on a six-pair memory exercise, with no
dropout. Training labels consist of exactly three tokens, so a fixed three-step
loop suffices. No translation quality or extrapolation test is implied.
"""
import json

import torch
from torch import nn
from torch.nn import functional as F

from tiny_transformer import Model, ROOT, check_and_trace

SRC = ["I", "We", "like", "enjoy", "tea", "milk", "coffee"]
TGT = ["BOS", "我", "我们", "喜欢", "爱喝", "茶", "牛奶", "咖啡"]
PAIRS = [
    (f"{person} {verb} {drink}", f"{zh} {v} {noun}")
    for person, zh in [("I", "我"), ("We", "我们")]
    for verb, v, drink, noun in [
        ("like", "喜欢", "tea", "茶"),
        ("like", "喜欢", "milk", "牛奶"),
        ("enjoy", "爱喝", "coffee", "咖啡"),
    ]
]


def encode(vocabulary, rows):
    return torch.tensor([[vocabulary.index(t) for t in row.split()] for row in rows])


class Translator(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.source, self.target = [nn.Embedding(len(v), width) for v in (SRC, TGT)]
        self.positions = nn.Embedding(3, width)
        self.encoder = nn.TransformerEncoderLayer(width, 2, 32, dropout=0, batch_first=True)
        self.self_attn = nn.MultiheadAttention(width, 2, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(width, 2, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, width))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.head = nn.Linear(width, len(TGT))

    def forward(self, source, prefix):
        def add_position(x):
            return x + self.positions(torch.arange(x.size(1), device=x.device))

        memory = self.encoder(add_position(self.source(source)))
        u = add_position(self.target(prefix))
        t = u.size(1)
        future = torch.ones((t, t), dtype=torch.bool, device=u.device).triu(1)
        u = self.norms[0](u + self.self_attn(u, u, u, attn_mask=future)[0])
        # Target queries read source keys and values. Their lengths may differ.
        update, weights = self.cross_attn(u, memory, memory, average_attn_weights=False)
        u = self.norms[1](u + update)
        return self.head(self.norms[2](u + self.ffn(u))), weights


def example():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    x = encode(SRC, [s for s, _ in PAIRS])
    y = encode(TGT, [t for _, t in PAIRS])
    shifted = F.pad(y[:, :-1], (1, 0), value=TGT.index('BOS'))
    model = Translator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    for _ in range(200):
        logits, _ = model(x, shifted)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        model.eval()
        prefix = shifted[:, :1]
        full, _ = model(x, shifted)
        for t in range(1, 4):
            logits, weights = model(x, prefix)
            assert weights.shape == (len(PAIRS), 2, t, 3)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
            torch.testing.assert_close(logits, full[:, :t], atol=1e-5, rtol=1e-4)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            prefix = torch.cat((prefix, nxt), dim=1)
            print(f"cross attention: 2 heads x {t} target x 3 source ->", TGT[nxt[0].item()])
        torch.testing.assert_close(prefix[:, 1:], y)
        print("translation:", PAIRS[0][0], "->", " ".join(TGT[i] for i in prefix[0, 1:]))
        decoder = Model()
        params = json.loads((ROOT / "model.json").read_text())
        decoder.load_state_dict({k:torch.tensor(v) for k, v in params.items()})
        actual = check_and_trace(decoder)
        saved = json.loads((ROOT / "traces.json").read_text())["records"]
        for row, ref in zip(actual, saved, strict=True):
            assert row["ids"] == ref["ids"] and row["tokens"] == ref["tokens"]
            for key in ["embedding", "logits"]:
                torch.testing.assert_close(torch.tensor(row[key]), torch.tensor(ref[key]))
            for layer, old in zip(row["layers"], ref["layers"], strict=True):
                for key in old:
                    torch.testing.assert_close(torch.tensor(layer[key]), torch.tensor(old[key]))
        for a, b in zip(actual[0]["layers"], actual[1]["layers"], strict=True):
            print("mean |difference| at tea:", sum(abs(u-v) for u, v in zip(a["h"][2], b["h"][2])) / 8)
        print("All pairs, prefixes and saved traces verified.")


if __name__ == "__main__":
    example()
