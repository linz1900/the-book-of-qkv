from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(19)
x, down = torch.randn(5, 8), torch.randn(8, 3)
up, pe = torch.randn(4, 3, 2), torch.randn(8, 2)
qc, qp = torch.randn(2, 4, 2)
args = (x, down, up, pe, qc, qp)
scores, z, kr = logits(*args)
q = torch.cat([qc, rotate(qp, 4)], -1)
k = torch.cat([z @ up, kr.expand(4, -1, -1)], -1)
torch.testing.assert_close(scores, (q[:, None] * k).sum(-1) / 2)
torch.testing.assert_close(scores, logits(*args, start=7)[0])
assert (z.nbytes, kr.nbytes, z.nbytes + kr.nbytes) == (60, 40, 100)
assert not torch.allclose(scores, logits(x, down, up, pe * 0, qc, qp)[0])
print(z.nbytes, kr.nbytes)
