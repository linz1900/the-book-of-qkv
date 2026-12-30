from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert abs(wx[0] / (2 / 192) - 1) < 0.1
assert abs(wk[0] / (2 / 64) - 1) < 0.1
assert len(vx) == len(vk) == 4
# Same random directions, ReLU preserves positive rescaling.
assert abs(vk[0] / vx[0] - 3) < 0.001
