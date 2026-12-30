from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(13)
block = TimeBlock()
x = torch.randn(1, 1, 3, 5).repeat(2, 1, 1, 1)
hidden, activated = block(x, torch.tensor([1, 20]))
assert hidden.shape == (2, 4, 3, 5)
delta = hidden[1] - hidden[0]
assert torch.allclose(delta, delta[:, :1, :1], atol=1e-6)
assert delta.abs().max().item() > 0.01
same, _ = block(x, torch.tensor([5, 5]))
assert torch.allclose(same[0], same[1])
print(hidden[:, :, 0, 0], activated[:, :, 0, 0])
