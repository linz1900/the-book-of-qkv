import pytest
from solution import decode


def test_same_text_has_two_distinct_model_states():
    entries = {(): {"A": 2., "A7": 1.}, ("A",): {"7": 1.},
               ("A", "7"): {"<end>": -float("inf")}, ("A7",): {"<end>": 0.}}
    calls = []

    def model(path):
        calls.append(path)
        return entries[path]

    pattern = r"[A-Z][0-9]"
    assert decode(model, pattern=pattern, max_tokens=2, max_nodes=4) == ("A7", "<end>")
    assert calls == list(entries)
    with pytest.raises(RuntimeError):
        decode(model, pattern=pattern, max_tokens=2, max_nodes=3)
    calls.clear()
    assert decode(model, pattern=pattern, max_tokens=1, max_nodes=3) == ("A7", "<end>")
    assert calls == [(), ("A",), ("A7",)]
