from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

images = torch.arange(12.0).view(3, 2, 2)
views, ids = make_views(images, 13)
p = partners(ids)
assert torch.equal(ids[p], ids)
assert (p != torch.arange(len(p))).all()
assert torch.equal(p[p], torch.arange(len(p)))
try:
    partners(torch.tensor([0, 0, 0]))
except ValueError:
    pass
else:
    raise AssertionError("ambiguous partner accepted")
print(ids, p, views[0], views[p[0]])
