from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

d, m = 16, 64
mlp = nn.Sequential(
    nn.Linear(d, m, bias=False), nn.GELU(), nn.Linear(m, d, bias=False)
)
h = budget_width(m, 8)
assert h == 40 and count(mlp) == 2048
sizes = [count(SwiGLU(d, w)) for w in [h, h + 8, m]]
assert sizes == [1920, 2304, 3072]
assert sizes[0] <= count(mlp) < sizes[1]
assert count(SwiGLU(d, budget_width(72, 8))) == 2 * d * 72
x = torch.randn(2, 3, d)
assert SwiGLU(d, h)(x).shape == mlp(x).shape == x.shape
print(h, count(mlp), sizes)
