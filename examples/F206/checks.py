from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

vectors = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
ids = torch.tensor([8, 8, 9, 9])
losses = per_view_loss(vectors, ids)
expected = math.log1p(2 / math.e)
assert torch.allclose(losses, torch.full((4,), expected))
assert per_view_loss(vectors[:2], ids[:2]).max() == 0
print(losses)
