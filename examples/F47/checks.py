from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

p = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
opt = torch.optim.Adam([p], lr=0.01)
rows = list(constant_steps(2.0, 5))
assert 3.16 < rows[0][0] < 3.17
for raw, fixed in rows:
    before = p.item()
    p.grad = p.new_tensor(2.0)
    opt.step()
    assert math.isclose(fixed, 2 / (2 + 1e-8))
    assert math.isclose(before - p.item(), 0.01 * fixed)
    print(raw, fixed)
assert next(constant_steps(0.0, 1)) == (0.0, 0.0)
