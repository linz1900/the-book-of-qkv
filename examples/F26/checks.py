from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert active.tolist() == [0, 2]
assert dw.tolist() == [[0, 0], [3, 4]]
assert db.tolist() == [0, 2]
assert inspect(torch.tensor([[8.0, 2.0]]))[1][0, 0] == 8
assert inspect(torch.tensor([[5.0, 0.0]]))[1][0, 0] == 0
assert inspect(torch.tensor([[5.0, 0.0]]))[0][0].item() == 0
