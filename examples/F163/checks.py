from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import log

p, q = torch.tensor([0.6, 0.2, 0.8]), torch.tensor([0.3, 0.4, 0.4])
for b in (0.0, 1.0, 2.0):
    r, g = shaped(p, q, 4.0, b)
    shift = b * log(2.0)
    torch.testing.assert_close(g, torch.tensor([4 - shift, 4.0, 4 - shift]))
    assert abs(r[1].item() - shift) < 1e-6
    assert (r[1] > 0).item() == (b > 0)
    print(b, r, g)
