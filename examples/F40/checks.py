from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

manual, correct, twice = compare([2, 0, 0], 0)
assert math.isclose(manual, correct, abs_tol=1e-12)
assert math.isclose(twice, 0.69950129923413)
assert compare([102, 100, 100], 0) == (manual, correct, twice)
assert compare([1000, -1000], 1)[:2] == (2000, 2000)
z = torch.tensor([1000.0, -1000.0])
assert torch.isneginf(z.softmax(0)[1].log())
assert z.log_softmax(0)[1] == -2000
print(manual, correct, twice)
