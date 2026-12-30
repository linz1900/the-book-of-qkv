from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert probe(8, 4) == (0.0, None)
assert probe(4, 8) == (1.0, 1.0)
assert probe(8, 8) == (1.0, 0.5)
assert probe(8, 8, window=8) == (1.0, 1.0)
print([probe(n, 8) for n in (4, 8)])
