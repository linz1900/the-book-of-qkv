from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

d, x, labels = fit()
pred = d(x).flatten() >= 0
assert (pred == labels).float().mean() > 0.8
assert d(torch.tensor([1.0, 0.5])) > 0 > d(torch.tensor([-1.0, -0.5]))
svg = draw(d, x, labels)  # pass a path as the fourth argument to save
assert svg.count("<circle ") == 160 and "<line " in svg
print("missed real points", int((~pred & labels.bool()).sum()))
