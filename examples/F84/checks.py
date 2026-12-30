from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q = torch.tensor([1.0, 0.0], dtype=torch.float64)
k = q.clone()
a, b, c = [score(q, k, m, n) for m, n in [(2, 3), (5, 6), (5, 7)]]
assert math.isclose(a, math.cos(1)) and math.isclose(a, b)
assert math.isclose(c, math.cos(2)) and not math.isclose(b, c)
assert math.isclose(score(q, k.flip(0), 2, 3), -math.sin(1))
x = torch.tensor(
    [[[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]]], dtype=torch.float64
)
y = rope(x, [1, 3])
torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
assert math.isclose(y[0, 0, 0, 3].item(), math.sin(0.01))
assert math.isclose(
    (y @ y.transpose(-1, -2))[0, 0, 0, 1].item(),
    -math.sin(2) - math.sin(0.02),
)
try:
    rope(x[..., :3], [1, 3])
except ValueError:
    pass
else:
    raise AssertionError("odd width accepted")
print(a, b, c)
