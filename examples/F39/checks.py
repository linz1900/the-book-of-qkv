from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

y = [1, 1, 0]
terms, g = tag_loss([0, 0, 0], y)
assert g.tolist() == [-0.5, -0.5, 0.5]
assert tag_loss([0, 0, 0], y, [1, 3, 1])[1].tolist() == [-0.5, -1.5, 0.5]
big, g2 = tag_loss([0, -1000, 1000], y)
assert big.tolist()[1:] == [1000, 1000]
assert g2.tolist() == [-0.5, -1, 1]
print(terms, g, big)
