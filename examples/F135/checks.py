from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q, s, restored = quantize([2.54, 0.02, 0.04])
assert q.tolist() == [127, 1, 2]
assert quantize([0.0, 0.0])[1] == 1
assert quantize([127.0, 0.02, 0.04])[0].tolist() == [127, 0, 0]
q, _, y = quantize([-100, 0.25, 0.75, 100], scale=0.5)
assert q.tolist() == [-127, 0, 2, 127]
assert y[-1] == 63.5
print(q, y)
