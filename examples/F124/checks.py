from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

full, head = audit(False), audit(True)
print(full, head)
assert full[:2] == (72, 72) and head[:2] == (72, 24)
assert full[2] > head[2] >= 2 * 24
assert not full[3] and head[3]
