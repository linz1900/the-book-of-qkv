from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert picked.tolist() == [[30, 30], [5, 4]]
assert back.tolist() == [[0, 0, 60], [4, 5, 0]]
picked.sum().backward()
assert x.grad.tolist() == [[0, 0, 2], [1, 1, 0]]
empty, zeros = route(x, torch.empty(2, 0, dtype=torch.long))
assert empty.shape == (2, 0) and not zeros.any()
