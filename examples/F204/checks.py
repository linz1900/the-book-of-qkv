from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(7)
model = TinyViT().eval()
x = torch.stack([torch.zeros(1, 4, 4), torch.ones(1, 4, 4)])
seq, hidden, scores = model(x)
assert seq.shape == hidden.shape == (2, 5, 8)
assert scores.shape == (2, 3)
assert torch.equal(seq[0, 0], seq[1, 0])
assert not torch.allclose(scores[0], scores[1])
print(seq.shape, hidden.shape, scores)
torch.testing.assert_close(scores, model.head(hidden[:, 0]))
