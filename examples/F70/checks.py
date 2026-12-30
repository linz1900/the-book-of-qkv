from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for f in (0.25, 0.75):
    states = trace(f)
    t = torch.arange(1, 4)
    expected = f**t + 0.2 * (1 - f**t) / (1 - f)
    assert torch.allclose(states[:, 0], expected)
    assert torch.allclose(states[:, 1], 0.5 * expected.tanh())
    print(f, states.detach())
assert torch.all(trace(0.75)[:, 0] > trace(0.25)[:, 0])
