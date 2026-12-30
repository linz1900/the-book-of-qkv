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


TARGET = ["bca?", "cab?", "abc?"]
KEEP = ["bca", "cab", "abc"]


@torch.no_grad()
def score(model):
    counts = []
    for prompts, gold in [(TARGET, "cab"), (KEEP, "bca")]:
        logits, _ = model(encode(prompts))
        guess = logits[:, -1].argmax(-1)
        counts.append(int((guess == encode([gold])[0]).sum()))
    return counts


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


import json


class Sessions:
    def __init__(self, model, cached=True):
        self.model, self.cached = model.eval(), cached
        self.sessions = {}

    def post(self, data):
        if not isinstance(data, dict):
            return 400, {"error": "expected object"}
        key, text, n = (data.get(k) for k in ("id", "text", "limit"))
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(text, str)
            or not text
            or any(c not in VOCAB for c in text)
            or type(n) is not int
            or not 1 <= n <= 32
        ):
            return 400, {"error": "bad input"}
        tail, h = self.sessions.get(key, ("", None))
        out = []
        for char, h in stream(self.model, tail + text, n, self.cached, h):
            out.append(char)
        reply = "".join(out)
        self.sessions[key] = (
            (reply[-1], h) if self.cached else (tail + text + reply, None)
        )
        return 200, {"text": reply}

    def __call__(self, env, start_response):
        if (env["REQUEST_METHOD"], env["PATH_INFO"]) != ("POST", "/generate"):
            code, reply = 404, {"error": "unknown route"}
        else:
            try:
                size = int(env.get("CONTENT_LENGTH") or 0)
                if not 0 < size <= 4096:
                    raise ValueError
                data = json.loads(env["wsgi.input"].read(size))
            except (ValueError, RecursionError):
                code, reply = 400, {"error": "bad JSON or size"}
            else:
                code, reply = self.post(data)
        status = {200: "200 OK", 400: "400 Bad Request", 404: "404 Not Found"}
        start_response(status[code], [("Content-Type", "application/json")])
        return [json.dumps(reply).encode()]


from io import BytesIO
from wsgiref.util import setup_testing_defaults


def request(app, sid, text, n):
    raw = json.dumps(dict(id=sid, text=text, limit=n)).encode()
    env, status = {}, []
    setup_testing_defaults(env)
    env.update(
        REQUEST_METHOD="POST",
        PATH_INFO="/generate",
        CONTENT_LENGTH=str(len(raw)),
    )
    env["wsgi.input"] = BytesIO(raw)
    reply = app(env, lambda s, headers: status.append(int(s[:3])))
    return status[0], json.loads(b"".join(reply))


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


def publish(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    base, trace = pretrain()
    save_baseline(root, base, trace)
    torch.save(adapt(base), root / "adapter.pt")
    (root / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf8")


def accept(root):
    root = Path(root)
    for name in ["vocab.json", "run.json", "base.pt", "adapter.pt"]:
        if not (root / name).is_file():
            raise FileNotFoundError(name)
    vocab = json.loads((root / "vocab.json").read_text(encoding="utf8"))
    if vocab != VOCAB:
        raise ValueError("vocabulary mismatch")
    base, info = load_baseline(root)
    env = info["environment"]
    if (env["python"], env["torch"]) != (
        platform.python_version(),
        str(torch.__version__),
    ):
        raise ValueError("runtime mismatch")
    if len(info["loss_before_update"]) != CFG["steps"]:
        raise ValueError("training trace mismatch")
    tuned = merge(
        base,
        torch.load(
            root / "adapter.pt", weights_only=True, map_location="cpu"
        ),
    )
    if score(base) != [0, 3] or score(tuned) != [3, 2]:
        raise AssertionError("task regression")
    api = Sessions(tuned)
    for i, (prompt, gold) in enumerate(zip(TARGET, "cab")):
        expected = "".join(c for c, _ in stream(tuned, prompt, 4, False))
        got = request(api, str(i), prompt, 4)
        if not expected.startswith(gold) or got != (200, {"text": expected}):
            raise AssertionError("generation or API mismatch")
    if request(api, "x", "!", 1)[0] != 400:
        raise AssertionError("bad input accepted")
    return {"base": score(base), "adapter": score(tuned), "api_cases": 4}
