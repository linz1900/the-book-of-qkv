from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import math

device = "cuda" if torch.cuda.is_available() else "cpu"
reports = [trial(k, device) for k in ("full", "lora", "q4")]
print(device, reports)
assert [r[0] for r in reports] == [2048, 2432, 768]
assert all(math.isfinite(r[2]) and r[2] >= 0 for r in reports)
assert all((r[1] is None) == (device == "cpu") for r in reports)
assert all(r[3] for r in reports)
assert not trial("lora", device, steps=0)[3]
