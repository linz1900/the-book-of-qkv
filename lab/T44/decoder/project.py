"""F271–277. A CPU-sized decoder, a repeatable resume test and a local WSGI API."""

import argparse
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

CONFIG = dict(
    seed=724, width=24, heads=3, context=24, steps=90, rank=4, length=9
)
S = CONFIG["length"]


def series(start, step, size=S):
    return "".join(str((start + step * i) % 8) for i in range(size))


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8"
    )


def prepare(root):
    # Group by starting digit before splitting. The reverse task is held for SFT.
    docs = [dict(group=i, text=">" + series(i, 1)) for i in range(8)]
    docs.append(docs[1].copy())
    seen = {}
    rows = []
    for n, row in enumerate(docs):
        digest = hashlib.sha256(row["text"].encode()).hexdigest()
        rows.append(
            dict(
                **row,
                id=n,
                sha256=digest,
                duplicate_of=seen.get(digest),
                split="train" if row["group"] < 6 else "heldout"
            )
        )
        seen.setdefault(digest, n)
    write(root / "corpus.json", rows)
    train = [
        r for r in rows if r["duplicate_of"] is None and r["split"] == "train"
    ]
    vocab = sorted(set("".join(r["text"] for r in train)) | {"<"})
    write(root / "vocab.json", vocab)
    return train, vocab


class Decoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        d = CONFIG["width"]
        self.token = nn.Embedding(size, d)
        self.pos = nn.Embedding(CONFIG["context"], d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.final = nn.LayerNorm(d)
        self.readout = nn.Linear(d, size)
        self.adapter = None

    def adapt(self, internal=True):
        self.requires_grad_(False)
        d, r = CONFIG["width"], CONFIG["rank"]
        self.adapter = nn.Sequential(
            nn.Linear(d, r, bias=False),
            nn.Linear(r, self.token.num_embeddings, bias=False),
        )
        nn.init.zeros_(self.adapter[1].weight)

        self.adapter = nn.ModuleDict({"out": self.adapter})
        if internal:
            for name, width in [("qkv", 3 * d), ("ff", d)]:
                a = nn.Sequential(
                    nn.Linear(d, r, bias=False), nn.Linear(r, width, bias=False)
                )
                nn.init.zeros_(a[1].weight)
                self.adapter[name] = a

    def forward(self, ids, past=None):
        b, t = ids.shape
        start = 0 if past is None else past[0].shape[-2]
        if start + t > CONFIG["context"]:
            raise ValueError("context exhausted")
        idx = torch.arange(start, start + t)
        x = self.token(ids) + self.pos(idx)
        h = CONFIG["heads"]
        z1 = self.n1(x)
        qkv = self.qkv(z1)
        if self.adapter is not None and "qkv" in self.adapter:
            qkv = qkv + self.adapter["qkv"](z1)
        q, k, v = [
            w.reshape(b, t, h, -1).transpose(1, 2) for w in qkv.chunk(3, -1)
        ]
        if past is not None:
            k, v = [
                torch.cat([old, new], dim=2) for old, new in zip(past, (k, v))
            ]
        # An appended query sees old keys and its own causal prefix.
        visible = torch.arange(start + t)[None, :] <= idx[:, None]
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        x = x + self.proj(z.transpose(1, 2).reshape(b, t, -1))
        z2 = self.n2(x)
        x = x + self.ff(z2)
        if self.adapter is not None and "ff" in self.adapter:
            x = x + self.adapter["ff"](z2)
        x = self.final(x)
        logits = self.readout(x)
        if self.adapter is not None:
            logits = logits + self.adapter["out"](x)
        return logits, (k, v)


def encode(texts, vocab):
    return torch.tensor([[vocab.index(c) for c in text] for text in texts])


def fit_step(model, opt, batch, first):
    # The prefix sign alone cannot predict the starting digit.
    opt.zero_grad(set_to_none=True)
    logits, _ = model(batch[:, :-1])
    loss = F.cross_entropy(
        logits[:, first:].transpose(1, 2), batch[:, 1 + first :]
    )
    loss.backward()
    opt.step()
    return loss.item()


def pretrain(root, train, vocab):
    torch.manual_seed(CONFIG["seed"])
    net = Decoder(len(vocab))
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    batch = encode([r["text"] for r in train], vocab)
    losses = []

    def step(model, optimizer):
        ids = torch.randperm(len(batch))[:4]
        loss = fit_step(model, optimizer, batch[ids], 0)
        return ids.tolist(), loss

    for i in range(CONFIG["steps"]):
        if i == 36:
            torch.save(
                dict(
                    model=net.state_dict(),
                    optim=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cursor=i,
                ),
                root / "resume.pt",
            )
        ids, value = step(net, opt)
        losses.append(value)
        if i == 36:
            uninterrupted = torch.get_rng_state()
            model2 = Decoder(len(vocab))
            optimizer2 = torch.optim.AdamW(model2.parameters(), lr=0.009)
            ck = torch.load(
                root / "resume.pt", weights_only=True, map_location="cpu"
            )
            model2.load_state_dict(ck["model"])
            optimizer2.load_state_dict(ck["optim"])
            torch.set_rng_state(ck["rng"])
            ids2, value2 = step(model2, optimizer2)
            assert ids == ids2 and value == value2 and ck["cursor"] == i
            for k, p in net.state_dict().items():
                assert torch.equal(p, model2.state_dict()[k]), k
            assert torch.equal(torch.get_rng_state(), uninterrupted)
            write(
                root / "resume-check.json",
                dict(cursor=i, batch_ids=ids, loss=value, weights_equal=True),
            )
    torch.save(net.state_dict(), root / "base.pt")
    write(root / "loss.json", losses)
    return net


@torch.inference_mode()
def generate(model, vocab, text, n, cached, profile=None):
    if not text or not 0 <= n <= CONFIG["context"] - len(text):
        raise ValueError("invalid prompt or length")
    ids = encode([text], vocab)
    kv = None
    result = []
    start = time.perf_counter()
    for i in range(n):
        logits, kv = model(ids, kv if cached else None)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        result.append(vocab[nxt.item()])
        if i == 0 and profile is not None:
            profile.append(time.perf_counter() - start)
        ids = nxt if cached else torch.cat([ids, nxt], dim=1)
    return "".join(result)


def evaluate(model, vocab):
    out = {}
    for tag, step in [(">", 1), ("<", -1)]:
        pairs = []
        for i in (6, 7):
            pred = generate(model, vocab, tag + str(i), S - 1, True)
            gold = series(i, step)[1:]
            pairs.append(dict(pred=pred, gold=gold))
        matches = sum(
            sum(x == y for x, y in zip(r["pred"], r["gold"])) for r in pairs
        )
        out[tag] = dict(
            pairs=pairs, correct=matches, total=(S - 1) * len(pairs)
        )
    return out


def tune(root, model, vocab):
    before = evaluate(model, vocab)
    seed = torch.get_rng_state()
    # Rehearse previous examples as a control against forgetting.
    batch = encode(
        [
            tag + series(i, step)
            for tag, step in [("<", -1), (">", 1)]
            for i in range(6)
        ],
        vocab,
    )
    outcomes = {}
    for tag, net in [("head_only", copy.deepcopy(model)), ("expanded", model)]:
        torch.set_rng_state(seed)
        net.adapt(internal=tag == "expanded")
        opt = torch.optim.AdamW(net.adapter.parameters(), lr=0.035)
        for _ in range(100):
            loss = fit_step(net, opt, batch, 1)
        outcomes[tag] = dict(
            parameters=sum(w.numel() for w in net.adapter.parameters()),
            last_training_nll=loss,
            metrics=evaluate(net, vocab),
        )

    base = torch.load(root / "base.pt", weights_only=True, map_location="cpu")
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in base.items())
    torch.save(model.adapter.state_dict(), root / "adapter.pt")
    after = evaluate(model, vocab)
    gate = {
        "retained": after[">"]["correct"] >= before[">"]["correct"],
        "improved": after["<"]["correct"] > before["<"]["correct"],
    }
    write(root / "decision.json", dict(checks=gate, accept=all(gate.values())))
    write(
        root / "quality.json",
        dict(before=before, ablation=outcomes, after=evaluate(model, vocab)),
    )


def reload(root):
    vocab = json.loads((root / "vocab.json").read_text())
    net = Decoder(len(vocab))
    net.load_state_dict(
        torch.load(root / "base.pt", weights_only=True, map_location="cpu")
    )
    net.adapt()
    net.adapter.load_state_dict(
        torch.load(root / "adapter.pt", weights_only=True, map_location="cpu")
    )
    return net.eval(), vocab


def api(model, vocab):
    # Stateless HTTP contract. Each call owns its cache, even for repeated request IDs.
    def app(env, start_response):
        try:
            if (
                env["REQUEST_METHOD"] != "POST"
                or env["PATH_INFO"] != "/generate"
            ):
                raise ValueError("POST /generate required")
            length = int(env["CONTENT_LENGTH"])
            if not 0 < length <= 4096:
                raise ValueError("invalid body length")
            body = json.loads(env["wsgi.input"].read(length))
            prompt, n = body["prompt"], body["n"]
            if type(n) != int or type(prompt) != str:
                raise ValueError("invalid field")
            result = dict(completion=generate(model, vocab, prompt, n, True))
            status = "200 OK"
        except (KeyError, ValueError, TypeError):
            status = "400 Bad Request"
            result = dict(error="invalid request")
        start_response(status, [("Content-Type", "application/json")])
        return [json.dumps(result).encode()]

    return app


def request(app, prompt, n):
    raw = json.dumps(dict(prompt=prompt, n=n)).encode()
    status = []
    result = app(
        dict(
            REQUEST_METHOD="POST",
            PATH_INFO="/generate",
            CONTENT_LENGTH=str(len(raw)),
            **{"wsgi.input": io.BytesIO(raw)}
        ),
        lambda s, h: status.append(s),
    )
    return status[0], json.loads(b"".join(result))


@torch.inference_mode()
def test_sessions(net, vocab):
    app = api(net, vocab)
    prompts = [">6", "<7"]
    states = [None, None]
    ids = [encode([p], vocab) for p in prompts]
    text = ["", ""]
    for _ in range(8):
        for j in (0, 1):
            scores, states[j] = net(ids[j], states[j])
            ref, _ = net(encode([prompts[j] + text[j]], vocab))
            torch.testing.assert_close(
                scores[:, -1], ref[:, -1], atol=2e-5, rtol=1e-5
            )
            ids[j] = scores[:, -1].argmax(-1, keepdim=True)
            text[j] += vocab[ids[j].item()]
    for j in (0, 1, 0):
        assert request(app, prompts[j], 8) == (
            "200 OK",
            {"completion": text[j]},
        )
    for p, n in [("?", 3), ("", 1), (">1", 100), (">1", -1), (">1", True)]:
        assert request(app, p, n)[0].startswith("400")
    return text


def benchmark(net, vocab):
    prompts = [">6", "<7", ">0123", "<7654"]
    data = {}
    for cache in [False, True]:
        ttft, times = [], []
        for rep in range(12):
            outputs = []
            for p in prompts:
                t = time.perf_counter()
                outputs.append(
                    generate(
                        net, vocab, p, 10, cache, ttft if rep >= 2 else None
                    )
                )
                if rep >= 2:
                    times.append(time.perf_counter() - t)
        data["cached" if cache else "recompute"] = dict(
            median_first_ms=1000 * median(ttft),
            tokens_per_s=10 * len(times) / sum(times),
            peak_gpu_bytes=None,
            outputs=outputs,
        )
    assert data["cached"]["outputs"] == data["recompute"]["outputs"]
    return data


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest.items():
        p = root / name
        if not p.is_file() or sha(p) != digest:
            raise ValueError("missing or changed: " + name)
    q = json.loads((root / "quality.json").read_text())
    gate = json.loads((root / "decision.json").read_text())
    accept = (
        q["after"][">"]["correct"] >= q["before"][">"]["correct"]
        and q["after"]["<"]["correct"] > q["before"]["<"]["correct"]
    )
    assert gate["accept"] == accept
    print("Adapter acceptance:", accept)
    net, vocab = reload(root)
    assert (
        evaluate(net, vocab)
        == json.loads((root / "quality.json").read_text())["after"]
    )
    assert test_sessions(net, vocab) == json.loads(
        (root / "sessions.json").read_text()
    )
    print(
        "PASS: artifact checks, held-out continuations, KV parity, interleaved requests and WSGI"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.directory
    if args.verify:
        verify(root)
        return
    root.mkdir(parents=True, exist_ok=False)
    train, vocab = prepare(root)
    write(
        root / "config.json",
        dict(**CONFIG, python=sys.version, torch=str(torch.__version__)),
    )
    net = pretrain(root, train, vocab)
    tune(root, net, vocab)
    net, vocab = reload(root)
    write(root / "sessions.json", test_sessions(net, vocab))
    write(root / "timing.json", benchmark(net, vocab))
    write(
        root / "manifest.json",
        {p.name: sha(p) for p in sorted(root.iterdir()) if p.is_file()},
    )
    verify(root)


if __name__ == "__main__":
    main()
