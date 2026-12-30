from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(36)
tied, free = Stack(True).eval(), Stack(False).eval()
free.load_state_dict(tied.state_dict())
x = torch.randn(2, 5, 3)
a, na, ca = inspect(tied, x)
b, nb, cb = inspect(free, x)
torch.testing.assert_close(a, b)
assert (na, nb) == (198, 542)
assert len(ca) == len(cb) == 3 and (len(set(ca)), len(set(cb))) == (1, 3)
with torch.no_grad():
    free.blocks[1].linear2.bias[0].add_(1)
biases = [m.linear2.bias[0].item() for m in free.blocks]
assert biases[0] == biases[2] != biases[1]
assert not torch.allclose(a, free(x))
print(na, nb, len(ca), len(cb))
