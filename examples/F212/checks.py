from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

images = torch.tensor([4, 9])
texts = torch.tensor([4, 4, 9])
a, b = targets(images, texts), targets(texts, images)
assert a.tolist() == [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
assert b.tolist() == [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
s = torch.tensor([[4.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
assert score_loss(s, images, texts) < score_loss(
    s[:, [0, 2, 1]], images, texts
)
try:
    targets(images, texts[:2])
except ValueError:
    pass
else:
    raise AssertionError("unmatched image")
print(a, b)
