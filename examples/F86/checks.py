from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

a = math.log(3)
content = torch.tensor([[2.0, -4.0]]).expand(3, -1)
gate = torch.tensor([[-a, 0.0], [0.0, 0.0], [a, 0.0]])
x = torch.cat([content, gate], dim=-1)
y = glu(x)
torch.testing.assert_close(y, nn.GLU(dim=-1)(x))
assert torch.allclose(y[:, 0], torch.tensor([0.5, 1.0, 1.5]))
assert (y[:, 1] == -2).all()
assert not torch.allclose(y, glu(torch.cat([gate, content], dim=-1)))
try:
    glu(x[:, :-1])
except ValueError:
    pass
else:
    raise AssertionError("uneven split accepted")
print(y)
