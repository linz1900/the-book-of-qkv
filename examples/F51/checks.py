from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rows = trace()
assert [r[1:] for r in rows[1:4]] == [(2.0, None), (2.0, 2.0), (2.0, 4.0)]
assert rows[-2][1:] == (1.6, 4.0)
assert rows[-1][1:] == (1.6, None)
assert trace(clear_between=True)[-2][1:] == (1.8, 2.0)
assert trace(clear_before_step=True)[-2][1:] == (2.0, None)
print(*rows, sep="\n")
