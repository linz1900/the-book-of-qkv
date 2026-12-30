import torch
from torch import nn
from torch.nn.functional import cross_entropy

VOCAB = "?abc"
TRAIN = [
    "abcabcab",
    "bcabcabc",
    "cabcabca",
    "ab?cabca",
    "bc?abcab",
    "ca?bcabc",
]
CFG = dict(seed=0, steps=60, batch=3, lr=0.03, emb=8, hidden=12)


def encode(texts, device="cpu"):
    return torch.tensor(
        [[VOCAB.index(c) for c in s] for s in texts],
        dtype=torch.long,
        device=device,
    )


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), CFG["emb"])
        self.gru = nn.GRU(CFG["emb"], CFG["hidden"], batch_first=True)
        self.head = nn.Linear(CFG["hidden"], len(VOCAB))

    def forward(self, x, h=None):
        out, h = self.gru(self.emb(x), h)
        return self.head(out), h


def start():
    torch.manual_seed(CFG["seed"])
    model = Tiny()
    return model, torch.optim.Adam(model.parameters(), lr=CFG["lr"]), []


def update(model, opt, pending):
    if not pending:
        pending.extend(torch.randperm(len(TRAIN)).tolist())
    batch = pending[: CFG["batch"]]
    del pending[: len(batch)]
    x = encode([TRAIN[i] for i in batch])
    scores, _ = model(x[:, :-1])
    loss = cross_entropy(scores.flatten(0, 1), x[:, 1:].flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    return batch, loss.item()


def pretrain():
    run = start()
    trace = [update(*run)[1] for _ in range(CFG["steps"])]
    return run[0].eval(), trace


import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory


def save_baseline(root, model, trace):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        machine=platform.machine(),
        device="cpu",
        threads=torch.get_num_threads(),
    )
    report = dict(
        environment=env,
        config=CFG,
        train=TRAIN,
        vocab=VOCAB,
        loss_before_update=trace,
    )
    (root / "run.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    torch.save(model.state_dict(), root / "base.pt")


def load_baseline(root):
    root = Path(root)
    r = json.loads((root / "run.json").read_text(encoding="utf8"))
    if (r["config"], r["vocab"], r["train"]) != (CFG, VOCAB, TRAIN):
        raise ValueError("run mismatch")
    model = Tiny()
    model.load_state_dict(
        torch.load(root / "base.pt", map_location="cpu", weights_only=True)
    )
    return model.eval(), r
