"""Both demonstrations use the same implementation as the tests."""
from solution import Deduplicator


def receipt():
    d = Deduplicator()
    first = [("text", "Red Cat")]
    second = [("text", " red   CAT "), ("text", " "), ("text", "red cats"),
              ("image", b"red cat"), ("image", b"red cat"), ("image", b"")]
    out = [list(d.filter(b)) for b in (first,second)]
    assert out == [first, second[2:4]]
    return out


# Use the eight-byte PNG signature as a stand-in for image bytes.
img = b"\x89PNG\r\n\x1a\n"
batches = [
    [("text", "GPU Rack"), ("image", img)],
    [("text", " gpu   RACK "), ("image", img),
     ("text", "  "), ("text", "GPU Racks")],
]


def demo():
    dedup = Deduplicator()
    for batch in batches:
        print(list(dedup.filter(batch)))


def check():
    d = Deduplicator()
    assert d.report()["text"]["drop_rate"] == 0.0
    first, second = batches
    assert list(d.filter(iter(first))) == first
    assert list(d.filter(iter(second))) == [second[-1]]

    report = d.report()
    assert report["text"] == dict(
        total=4, kept=2, duplicate=1, blank=1, drop_rate=0.5
    )
    assert report["image"] == dict(
        total=2, kept=1, duplicate=1, blank=0, drop_rate=0.5
    )

    assert not d.accept("image", b"")
    assert d.accept("text", "CAFÉ")
    assert not d.accept("text", "cafe\u0301")
    assert d.accept("image", b"gpu rack")
    assert not d.accept("image", b"gpu rack")
    assert list(d.filter([])) == []

    for kind, value in [("text", b"x"), ("image", "x"), ("audio", b"x")]:
        try:
            d.accept(kind, value)
        except ValueError:
            continue
        raise AssertionError((kind, value))


if __name__ == "__main__":
    check()
    print(receipt())
    demo()
