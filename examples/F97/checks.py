from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

labels = torch.tensor([[1, 0, 1, 0], [-100, 1, 0, -100]])
p = torch.tensor(
    [
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.1, 0.9]],
        [[0.75, 0.25], [0.25, 0.75], [0.9, 0.1], [0.1, 0.9]],
    ],
    dtype=torch.float64,
)
logits = p.log()
separate = [(logits[:1], labels[:1]), (logits[1:, :3], labels[1:, :3])]
assert [totals(x, y)[1] for x, y in separate] == [3, 2]
nll, count = totals(logits, labels)
assert count == 5 and math.isclose(nll, 7 * math.log(2))
assert int((labels != -100).sum()) - len(labels) == 4
expected = 2 ** (7 / 5)
empty = (logits, torch.full_like(labels, -100))
assert math.isclose(perplexity(separate), expected)
assert math.isclose(perplexity([empty, (logits, labels)]), expected)
try:
    perplexity([empty])
except ValueError:
    pass
else:
    raise AssertionError("undefined perplexity")
print(nll, count, expected)
