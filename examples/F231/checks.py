from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

layer = nn.Linear(6, 1, bias=False)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0.1, -0.7, -0.2, 0.9, -0.3, 0.4]]))
prune.l1_unstructured(layer, "weight", amount=2)
assert layer.weight_mask.tolist() == [[0, 1, 0, 1, 1, 1]]
prune.l1_unstructured(layer, "weight", amount=1)
mask = layer.weight_mask.clone()
assert mask.tolist() == [[0, 1, 0, 1, 0, 1]]
after = update(layer)
assert torch.equal(after == 0, mask == 0)
assert layer.weight_orig.grad[mask == 0].count_nonzero() == 0
prune.remove(layer, "weight")
assert torch.equal(layer.weight, after)
free = update(layer)
torch.testing.assert_close(free[mask == 0], torch.full((3,), -0.01))
print(after, free)
