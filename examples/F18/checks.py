from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert s.shape == (2, 3, 2, 5)
for b in range(2):
    for h in range(3):
        for i in range(2):
            for j in range(5):
                assert s[b, h, i, j] == q[b, h, i].dot(k[b, h, j])
assert torch.equal(s.sum(0), torch.einsum("bhid,bhjd->hij", q, k))
try:
    scores(q, k[:1])
except ValueError:
    pass
else:
    raise AssertionError("unexpected broadcast")
