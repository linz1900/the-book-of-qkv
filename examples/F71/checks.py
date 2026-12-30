from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

table = torch.randn(8, 6, generator=torch.Generator().manual_seed(12))
sentence = torch.tensor([1, 2, 3, 4])  # I like tea .
inputs, targets = sentence[:-1], sentence[1:]
full = scores(inputs, table)
assert full.shape == (len(targets), 8)
for n in range(1, 4):
    torch.testing.assert_close(full[n - 1], scores(inputs[:n], table)[-1])
grown, calls = generate(inputs[:2], table, 3)
assert calls == [2, 3, 4] and grown[2] == full[1].argmax()
assert torch.equal(scores(grown, table)[1:4].argmax(-1), grown[2:])
print(targets, grown, calls)
