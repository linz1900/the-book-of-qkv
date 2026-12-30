from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

vocab = ["?", "I", "like", "tea", "."]
ids = torch.tensor([[1, 2, 3]])
logits = torch.tensor(
    [
        [
            [0.0, 0.0, 9.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 7.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 5.0],
        ]
    ]
)
out = append_greedy(ids, logits)
assert out.tolist() == [[1, 2, 3, 4]]
assert torch.equal(out, append_greedy(ids, logits.softmax(-1)))
assert append_greedy(ids[:, :1], logits[:, :1]).tolist() == [[1, 2]]
try:
    append_greedy(ids[:, :0], logits[:, :0])
except ValueError:
    pass
else:
    raise AssertionError("empty prompt accepted")
print([vocab[i] for i in out[0].tolist()])
