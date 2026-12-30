from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = torch.tensor(
    [[12.0, 1.0, -1.0, 1.0], [-8.0, 1.0, 1.0, -1.0], [10.0, -1.0, 1.0, -1.0]]
)
w = torch.tensor([[0.049, 1.0, -0.6, 0.3]])
(alpha, error, best), trials = search(x, w)
assert fake4(w)[0, 0] == 0 and best[0, 0] != 0
assert alpha == 0.75 and error < trials[0][1]
silent = x.clone()
silent[:, 0] = 0
assert torch.isfinite(search(silent, w)[0][2]).all()
print([(a, mse) for a, mse, _ in trials])
