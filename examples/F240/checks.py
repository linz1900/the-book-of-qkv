from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

gpu = torch.cuda.is_available()
device, size = ("cuda", 1024) if gpu else ("cpu", 128)
x = torch.randn(size, size, device=device)
y, host, elapsed = measure(x, torch.eye(size, device=device))
torch.testing.assert_close(y, x, rtol=0.001, atol=0.001)
assert host > 0 and ((elapsed is not None) == gpu)
if gpu:
    assert elapsed > 0
    print("host submission / stream ms per product", host, elapsed)
else:
    print("CPU wall ms per product", host)
