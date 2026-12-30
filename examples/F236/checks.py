from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

w = torch.tensor([[0.144, 0.142]], dtype=torch.float64)
x = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=w.dtype)
q, history = compensate(w, x)
direct = quantize(w)
assert abs(history[0][0, 1].item() - (0.142 + 0.044 * 14 / 14.1)) < 1e-10
torch.testing.assert_close(q, w.new_tensor([[0.1, 0.2]]))


def mse(candidate):
    return (x @ (candidate - w).T).square().mean().item()


assert mse(q) < mse(direct)
orthogonal = torch.eye(2, dtype=w.dtype)
assert torch.equal(compensate(w, orthogonal)[0], direct)
print(history, "direct / compensated MSE", mse(direct), mse(q))
