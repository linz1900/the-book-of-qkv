from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q, k, v = project(torch.eye(3))
w, y = read(q, k, v)
assert torch.allclose(w[-1], torch.tensor([0.5, 0.25, 0.25]))
assert torch.allclose(y[-1], torch.tensor([3.0, 3.0]))
delta = torch.tensor([2.0, -2.0])
changed = v.clone()
changed[0] += delta
w2, y2 = read(q, k, changed)
assert torch.equal(w, w2)
torch.testing.assert_close(y2 - y, w[:, :1] * delta)
torch.testing.assert_close(y2[-1], torch.tensor([4.0, 2.0]))
changed = v.clone()
changed[-1] += 100
assert torch.equal(read(q, k, changed)[1][:2], y[:2])
assert not torch.allclose(read(q, k * 0, v)[0][-1, 1:], w[-1, 1:])
print(w, y, y2)
q4 = torch.zeros(3, 4)
q4[:, 0] = 1
k4 = torch.zeros_like(q4)
k4[0, 0] = 2 * math.log(2)
torch.testing.assert_close(
    read(q4, k4, v)[0][-1], torch.tensor([0.5, 0.25, 0.25])
)
