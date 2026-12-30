from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

s = torch.tensor([[0.0, 4.0, 0.0], [4.0, 5.0, 4.0], [4.5, 1.0, 6.0]])
texts, images = retrieve(s)
assert texts.tolist() == [1, 1, 2]
assert images.tolist() == [2, 1, 2]
assert images[texts[0]].item() != 0
assert s.softmax(1).argmax(0)[1] == 0  # wrong reverse ranking
assert s.T.softmax(1).argmax(1)[1] == 1
assert retrieve(s[:2])[1].tolist() == [1, 1, 1]
print(texts, images)
