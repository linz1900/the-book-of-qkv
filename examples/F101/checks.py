from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

cached = []
for prefix, sent in [
    ("ra", [(0, "r"), (1, "a")]),
    ("rai", [(2, "i")]),
    ("rain", [(3, "n")]),
]:
    old = len(cached)
    cached = commit(cached, prefix, sent)
    print(
        "before",
        list(range(old)),
        "sent",
        sent,
        "after",
        list(range(len(cached))),
    )
    assert cached == list(enumerate(prefix))
assert len(cached) == 4
double = commit(cached, "rain!!", [(4, "!"), (5, "!")])
assert [i for i, token in double[-2:]] == [4, 5]
for prefix, sent in [
    ("rain!", [(3, "n"), (4, "!")]),
    ("rain!!", [(5, "!")]),
    ("rain!", []),
    ("sain!", [(4, "!")]),
]:
    try:
        commit(cached, prefix, sent)
    except ValueError:
        continue
    raise AssertionError((prefix, sent))
