import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

RAW = [
    ("t1", "cycle", "abcabcab"),
    ("t2", "cycle", "bcabcabc"),
    ("t3", "cycle", "cabcabca"),
    ("t4", "marked", "ab?cabca"),
    ("t5", "marked", "bc?abcab"),
    ("t6", "marked", "ca?bcabc"),
    ("d1", "cycle", " ABCABCAB "),
    ("q1", "reverse", "bca?c"),
    ("q2", "reverse", "cab?a"),
    ("q3", "reverse", "abc?b"),
    ("k1", "keep", "bcab"),
    ("k2", "keep", "cabc"),
    ("k3", "keep", "abca"),
]
SPLIT = {
    "cycle": "train",
    "marked": "train",
    "reverse": "eval",
    "keep": "eval",
}


def prepare(rows):
    seen, sources, duplicates = {}, {}, {}
    kept = {"train": [], "eval": []}
    for doc, family, raw in rows:
        split = SPLIT[family]
        text = raw.strip().casefold()
        if doc in sources or not text:
            raise ValueError("duplicate ID or empty document")
        sources[doc] = dict(
            family=family,
            raw=raw,
            split=split,
            sha256=sha256(raw.encode()).hexdigest(),
        )
        if text in seen:
            owner = seen[text]
            if sources[owner]["split"] != split:
                raise ValueError("cross-split duplicate")
            duplicates[doc] = owner
            continue
        seen[text] = doc
        kept[split].append(dict(id=doc, text=text))
    vocab = "".join(sorted(set("".join(r["text"] for r in kept["train"]))))
    for group in kept.values():
        for row in group:
            row["tokens"] = [vocab.index(c) for c in row["text"]]
    return {
        "source": "synthetic cycles v1",
        "normalization": "strip+casefold",
        "sources": sources,
        "duplicates": duplicates,
        "vocab": vocab,
        **kept,
    }


def export(root, data):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for key, obj in [
        ("manifest", data),
        ("vocab", data["vocab"]),
        ("train", [r["text"] for r in data["train"]]),
    ]:
        (root / (key + ".json")).write_text(
            json.dumps(obj, indent=2), encoding="utf8"
        )
