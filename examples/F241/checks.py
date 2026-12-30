from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert roofline(4, 10000, 600) == (1 / 12, 50.0)
assert bandwidth(1_000_000, 4, 0.2) == 60.0  # unit conversion fixture
gpu = torch.cuda.is_available()
out, rate = vector_add("cuda", 2**24) if gpu else vector_add("cpu", 257)
assert torch.all(out == 3)
assert (rate is not None) == gpu
print("CUDA effective GB/s", rate if gpu else "unavailable")
