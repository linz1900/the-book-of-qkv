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


from copy import deepcopy
from hashlib import sha256


def base_id(model):
    digest = sha256(VOCAB.encode())
    for name, t in model.state_dict().items():
        digest.update(name.encode())
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def adapt(model):
    model.requires_grad_(False)
    torch.manual_seed(0)
    a = nn.Parameter(0.1 * torch.randn(2, CFG["hidden"]))
    b = nn.Parameter(torch.zeros(len(VOCAB), 2))
    opt = torch.optim.Adam([a, b], lr=0.1)
    _, marked = model(encode(["ca?", "ab?", "bc?"]))
    _, plain = model(encode(["ca", "ab", "bc"]))
    features = torch.cat([marked[0], plain[0]])
    targets = encode(["cabbca"])[0]
    for _ in range(60):
        logits = model.head(features) + (features @ a.T) @ b.T
        loss = cross_entropy(logits, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {
        "base": base_id(model),
        "rank": 2,
        "scale": 1.0,
        "A": a.detach(),
        "B": b.detach(),
    }


@torch.no_grad()
def merge(model, delta):
    if delta["base"] != base_id(model):
        raise ValueError("wrong base")
    result = deepcopy(model)
    result.head.weight.add_(delta["scale"] * (delta["B"] @ delta["A"]))
    return result.eval()


def stream(model, text, limit, cached=True, h=None):
    device = model.head.weight.device
    if not text or limit < 1 or (h is not None and not cached):
        raise ValueError("invalid generation request")
    for _ in range(limit):
        with torch.no_grad():
            z, h = model(encode([text], device), h)
            char = VOCAB[z[0, -1].argmax().item()]
        yield char, h
        if cached:
            text = char
        else:
            text, h = text + char, None


from statistics import median
from time import perf_counter_ns

PROMPTS = ["bca?", "cab?", "abc?", "bca", "cab", "abc"]
GOLD = "cabbca"


def replay(model, cached):
    device = model.head.weight.device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    ttft, outputs = [], []
    start = perf_counter_ns()
    for prompt in PROMPTS:
        sent = perf_counter_ns()
        tokens = stream(model, prompt, 16, cached)
        first, _ = next(tokens)
        ttft.append((perf_counter_ns() - sent) / 1e6)
        outputs.append(first + "".join(c for c, _ in tokens))
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = (perf_counter_ns() - start) / 1e9
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    hits = sum(out[0] == y for out, y in zip(outputs, GOLD))
    return dict(
        ttft_ms=median(ttft),
        tokens_s=sum(map(len, outputs)) / elapsed,
        peak_gpu_bytes=peak,
        first_correct=hits,
        outputs=outputs,
    )
