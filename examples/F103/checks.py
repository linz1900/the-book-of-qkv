from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

alphabet = "|rainsow!"
model, _ = fit(["s|", "rain|"], alphabet, cpu)
prompts = torch.tensor([[5], [1]])
out, lengths, active = batch_greedy(model, prompts, [0], 0, 7)
assert lengths.tolist() == [2, 5] and not active.any()
assert out.tolist() == [[5, 0, 0, 0, 0], [1, 2, 3, 4, 0]]
short, lengths2, active2 = batch_greedy(model, prompts, [0], 8, 2)
assert short.tolist() == [[5, 0, 8], [1, 2, 3]]
assert lengths2.tolist() == [2, 3] and active2.tolist() == [False, True]
_, limits, flags = batch_greedy(model, prompts, [0, 3], 8, 7)
assert limits.tolist() == [2, 3] and not flags.any()
print(["".join(alphabet[j] for j in row[:n]) for row, n in zip(out, lengths)])
