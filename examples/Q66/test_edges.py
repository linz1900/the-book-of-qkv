import pytest
from solution import Deduplicator


def test_lazy_delivery_error_and_next_batch():
    d = Deduplicator()
    original = ("text", " É ")
    incoming = iter([original, ("image", "bad"), ("text", "later")])
    stream = d.filter(incoming)
    assert d.report()["text"]["total"] == 0
    assert next(stream) == original
    with pytest.raises(ValueError):
        next(stream)
    image = ("image", "é".encode("utf-8"))
    assert list(d.filter([("text", "e\u0301"), image])) == [image]
    assert d.report()["text"] == dict(total=2, kept=1, duplicate=1, blank=0, drop_rate=.5)
    assert d.report()["image"] == dict(total=1, kept=1, duplicate=0, blank=0, drop_rate=0.)
    assert list(d.filter(incoming)) == [("text", "later")]
