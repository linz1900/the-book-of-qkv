from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

better, level, worse = [advantage_step(2.0, v) for v in (1.0, 2.0, 3.0)]
assert [better[0], level[0], worse[0]] == [1.0, 0.0, -1.0]
assert better[1] == -0.5 and worse[1] == 0.5
assert better[2] > level[2] == 0.5 > worse[2]
print(better, level, worse)
