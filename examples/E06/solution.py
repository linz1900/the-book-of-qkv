"""流式去重，跨批保留指纹。Deduplicate across batches using in-memory fingerprints."""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
from typing import Iterable, Iterator
from unicodedata import normalize


class Deduplicator:
    """Keep the original record, compare normalized text or exact image bytes.
    图像按字节判重。换编码或重压缩后的图像可能被当成新图。
    """
    def __init__(self):
        self.seen: set[tuple[str, bytes]] = set()
        self.counts = {"text": Counter(), "image": Counter()}

    def accept(self, kind: str, value: str | bytes) -> bool:
        if kind == "text" and isinstance(value, str):
            folded = normalize("NFC", value.casefold())
            raw = " ".join(folded.split()).encode("utf-8")
        elif kind == "image" and isinstance(value, bytes):
            raw = value
        else:
            raise ValueError("expected text:str or image:bytes")
        stats = self.counts[kind]
        stats["total"] += 1
        if not raw:
            stats["blank"] += 1
            return False
        # 不同模态的字节可能相同。Keep separate namespaces.
        key = (kind, sha256(raw).digest())
        if key in self.seen:
            stats["duplicate"] += 1
            return False
        self.seen.add(key)
        stats["kept"] += 1
        return True

    def filter(self, stream: Iterable[tuple[str, str | bytes]]) -> Iterator:
        for kind, value in stream:
            if self.accept(kind, value):
                yield kind, value

    def report(self):
        summary = {}
        for kind, counts in self.counts.items():
            row = {k: counts[k] for k in ("total","kept","duplicate","blank")}
            removed = row["duplicate"] + row["blank"]
            row["drop_rate"] = removed / row["total"] if row["total"] else 0.
            summary[kind] = row
        return summary


if __name__ == "__main__":
    d = Deduplicator()
    assert d.report()["text"]["drop_rate"] == 0.
    first = [("text", "Red Cat")]
    second = [("text", " red   CAT "), ("text", " "), ("text", "red cats"),
              ("image", b"red cat"), ("image", b"red cat"), ("image", b"")]
    assert list(d.filter(first)) == [first[0]]
    assert list(d.filter(iter(second))) == second[2:4]
    info = d.report()
    assert info["text"] == dict(total=4, kept=2, duplicate=1, blank=1, drop_rate=.5)
    assert info["image"]["kept"] == 1 and info["image"]["duplicate"] == 1
    assert d.accept("text", "CAFÉ") and not d.accept("text", "cafe\u0301")
    try:
        d.accept("image", "not bytes")
    except ValueError:
        print(info)
    else:
        raise AssertionError("wrong modality")
