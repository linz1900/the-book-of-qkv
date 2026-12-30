from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert mib(512) == (4, 4)
assert mib(1024) == (8, 16)
assert mib(1, 1024)[1] == 16 / 1024
assert mib(1024, width=4) == (16, 32)
print(mib(512), mib(1024))
