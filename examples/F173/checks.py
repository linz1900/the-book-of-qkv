from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

answers = ["FINAL=4", "FINAL=5", "FINAL=6", "?", "FINAL=8"]
actions = torch.tensor([[0, 1], [2, 2], [0, 3]])
fmt, r, mixed, p = train_group_batch(answers, actions, [4, 6, 8])
assert r.tolist() == [[1, 0], [1, 1], [0, 0]]
assert fmt.sum() == 5 and r.sum() == 3 and mixed == 1
assert p[0, 0] > 0.2 > p[0, 1]
torch.testing.assert_close(p[1:], torch.full((2, 5), 0.2))
assert score("FINAL=4 or 5", 4) == (0, 0)
print(r, mixed, p)
assert score("  FINAL=+042  ",42)==(1,1)
assert score("FINAL=-3",-3)==(1,1)
assert score("FINAL=1234567890123",1234567890123)==(0,0)
