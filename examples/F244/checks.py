from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

device = "cuda" if triton is not None else "cpu"
for n in (0, 1, 127, 128, 129, 257):
    x = torch.arange(n, dtype=torch.float32, device=device)
    y = x * 2 + 1
    out = add(x, y)
    assert out[-1] == -777
    assert torch.equal(out[:-1], x + y)
    if n == 257:
        assert out[256] == 769
print("Triton" if device == "cuda" else "CPU mask check")
