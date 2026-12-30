from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rows = cosine()
assert [b for b, _ in rows] == [3, 6, 9, 12, 15]
rates = [r for _, r in rows]
assert rates == [r for _, r in cosine(accumulation=1)]
for i, r in enumerate(rates):
    assert math.isclose(r, 0.06 + 0.05 * math.cos(math.pi * i / 4))
assert all(a > b for a, b in zip(rates, rates[1:]))
print(rows)
