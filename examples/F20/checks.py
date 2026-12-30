from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert packed.tolist() == [0, 2, 4]
assert full.tolist() == [[0, 0, 2], [0, 4, 0]]
assert x[torch.tensor([False, True])].shape == (1, 3)
packed.fill_(99)
assert x[0, 0] == 0
none, zeros = pick_or_fill(x, torch.zeros_like(keep))
assert none.numel() == 0 and not zeros.any()
assert torch.equal(x.masked_select(keep), x[keep])
assert torch.equal(x[torch.tensor([True, False])], x[:1])
