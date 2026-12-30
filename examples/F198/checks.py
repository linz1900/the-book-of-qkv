from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.tensor([[2.0, 1.0], [-1.0, -0.25], [0.5, -0.25], [1.0, 0.0]])
prior = torch.tensor([0.0, 0.0, 0.0, -1.75])
h = torch.stack([x, prior[:, None].expand_as(x)], -1)
target = x.mean(1) > 0
layer = make_attention()
fixed = benchmark(layer, h, target, None)
early = benchmark(layer, h, target, 1.0)
assert fixed[:2] == (1.0, [4, 4, 4, 4])
assert early[:2] == (0.75, [1, 2, 4, 1])
assert fixed[2] > 0 and early[2] > 0
assert torch.equal(classify(layer, h, float("inf"))[0], target)
print("accuracy, rounds, CPU ms", fixed, early)
