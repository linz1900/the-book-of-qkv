from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

path, status = rollout(1, 8)
assert status == "terminated" and len(path) == 2
assert path == [(("2+2?",), "4", 0), (("2+2?", "4"), "<eos>", 1)]
assert rollout(1, 1) == (path[:1], "truncated")
assert rollout(2, 8)[0][-1][-1] == 0
print(path)
