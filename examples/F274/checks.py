from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from pathlib import Path
from tempfile import TemporaryDirectory

base, _ = pretrain()
before = score(base)
key = base_id(base)
delta = adapt(base)
assert base_id(base) == key and before == [0, 3]
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "adapter.pt"
    torch.save(delta, path)
    saved = torch.load(path, weights_only=True)
tuned = merge(base, saved)
after = score(tuned)
assert after == [3, 2] and score(base) == before
_, state = base(encode(TARGET))
h = state[0]
direct = base.head(h) + (h @ saved["A"].T) @ saved["B"].T
torch.testing.assert_close(tuned.head(h), direct)
try:
    merge(Tiny(), saved)
except ValueError as err:
    assert str(err) == "wrong base"
else:
    raise AssertionError("wrong checkpoint")
print("target, retained out of 3", before, after)
