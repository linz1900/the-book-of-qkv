from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert torch.equal(y, a @ b)
all_pairs = a[:, None] @ b
assert all_pairs.shape == (2, 2, 3, 5)
assert torch.equal(all_pairs[1, 1], y[1])
assert not torch.equal(all_pairs[1, 0], y[1])
for wrong in (b[:1], b[:, :3]):
    try:
        paired(a, wrong)
    except ValueError:
        continue
    raise AssertionError("incompatible input")
