from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

words = torch.tensor([[0.0, 4.0], [2.0, 1.0]])
pos = torch.tensor([[0.0, 0.0], [1.0, 1.0], [-1.0, 2.0]])
ids = torch.tensor([[1, 0, 1]])
x = embed(ids, words, pos)
assert x.tolist() == [[[2.0, 1.0], [1.0, 5.0], [1.0, 3.0]]]
assert torch.equal(x[0, 2] - x[0, 0], pos[2] - pos[0])
assert torch.equal(x[0] - pos, words[ids[0]])
assert torch.equal(embed(ids[:, 2:], words, pos, 2), x[:, 2:])
try:
    embed(ids[:, 2:], words, pos, 3)
except ValueError:
    pass
else:
    raise AssertionError("position overflow accepted")
print(x)
