from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

first, second = two_rounds()
assert torch.equal(first[1], first[2])
assert not torch.equal(first[1], second[1])
assert torch.equal(first[3], second[1])
assert torch.equal(first[2], second[2]) and second[2].abs().sum() == 0
print(first, second)
