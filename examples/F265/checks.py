from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

raw, digest = freeze(TASK)
first = replay(raw, digest)
assert first["q1"]["correct"] and not first["q2"]["correct"]
assert first["q2"]["raw"] == "2"
assert replay(raw, digest) == first
try:
    replay(raw.replace(b"Compute", b"Add"), digest)
except ValueError as err:
    assert str(err) == "snapshot changed"
else:
    raise AssertionError("prompt change went unnoticed")
print(first, sum(r["correct"] for r in first.values()) / len(first))
