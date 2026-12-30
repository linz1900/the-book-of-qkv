from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

table = torch.tensor([[1.0, 2.0], [-2.0, 4.0], [1.0, 2.1], [0.0, 1.0]])
ids = torch.tensor([[0, 1, 2, 0], [3, 2, 1, 0]])
p = torch.tensor([2, 0, 3, 1])
new, new_ids = relabel(table, ids, p)
ref = embedding(ids, table)
assert new_ids[0].tolist() == [2, 0, 3, 2]
assert torch.equal(embedding(new_ids, new), ref)
assert not torch.equal(embedding(new_ids, table), ref)
assert not torch.equal(embedding(new_ids, table[p]), ref)
print(new_ids, embedding(new_ids, new))
