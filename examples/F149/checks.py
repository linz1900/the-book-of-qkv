from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

ids = torch.tensor([[0, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
mask = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 0, 0, 0]], dtype=torch.bool)
p1 = torch.tensor([[0.3, 0.8, 0.5, 0.2, 0.6], [0.3, 0.8, 0.4, 0.1, 0.6]])
z = torch.stack((1 - p1, p1), dim=-1).log()
expected = torch.tensor([0.8 * 0.5, 0.7]).log()
torch.testing.assert_close(completion_logp(z, ids, mask), expected)
z[0, 0] = 0  # predicts a prompt token
z[0, 3:] = 0  # padding or unused
torch.testing.assert_close(completion_logp(z, ids, mask), expected)
z[0, 1] = 0
assert abs(completion_logp(z, ids, mask)[0].exp().item() - 0.25) < 1e-6
empty = mask.clone()
empty[1] = False
try:
    completion_logp(z, ids, empty)
except ValueError as error:
    assert "empty completion" in str(error)
else:
    raise AssertionError("truncated response accepted")
print(expected)
