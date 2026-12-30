from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q = torch.tensor([-1.0, 0.0, 1.0, 2.0])
mha, dm = intervene(q, 4)
mqa, dq = intervene(q, 1)
torch.testing.assert_close(mha, mqa)
assert dm.nonzero().flatten().tolist() == [0]
torch.testing.assert_close(dq, 10 * q.sigmoid())
assert dq[1] == 5 and torch.all(dq.diff() > 0)
print(dm, dq)
