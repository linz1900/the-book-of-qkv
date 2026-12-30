from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

device = "cuda" if triton is not None else "cpu"
rows = 2049 if device == "cuda" else 7
x = torch.randn(rows, 513, device=device)
bias = torch.linspace(-1.0, 1.0, 513, device=device)
x[-1, -1] = 2.0
a, b, timing = compare(x, bias)
torch.testing.assert_close(a, b)
assert b.min() >= 0 and b[-1, -1] == 3
assert (timing is None) == (device == "cpu")
print(timing or "CPU arithmetic check only")
