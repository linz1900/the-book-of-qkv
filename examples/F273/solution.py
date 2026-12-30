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


from io import BytesIO


def checkpoint(run, step):
    model, opt, pending = run
    buf = BytesIO()
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            pending=pending,
            step=step,
            train=TRAIN,
            config=CFG,
            vocab=VOCAB,
        ),
        buf,
    )
    return buf.getvalue()


def resume(blob):
    state = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    if (state["train"], state["config"], state["vocab"]) != (
        TRAIN,
        CFG,
        VOCAB,
    ):
        raise ValueError("incompatible run")
    model, opt, _ = start()
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return (model, opt, state["pending"]), state["step"]
