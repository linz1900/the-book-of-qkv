from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert coverage(centers.repeat(5, 1))[1:] == (4, 0)
assert coverage(centers[0].repeat(1000, 1))[1:] == (1, 0)
assert coverage(torch.zeros(10, 2))[1:] == (0, 10)
counts, covered, outliers = coverage(train())
assert sum(counts) + outliers == 1000 and 0 <= covered <= 4
print(counts, "covered", covered, "outliers", outliers)
