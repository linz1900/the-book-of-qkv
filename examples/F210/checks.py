from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(9)
x = torch.eye(3)
y = torch.tensor(
    [[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]]
)
before, after = fit(x, y)
assert after.diag().mean() > before.diag().mean()
assert torch.equal(after.argmax(0), torch.arange(3))
assert torch.equal(after.argmax(1), torch.arange(3))
assert math.isclose(
    clip_loss(torch.ones(3, 3)).item(), math.log(3), rel_tol=1e-6
)
print(before.diag(), after.diag())
