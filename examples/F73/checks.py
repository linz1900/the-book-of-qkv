from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(73)
model = Decoder().eval()
ids = torch.tensor([[1, 2, 3]])  # I like tea
with torch.no_grad():
    y, shapes = model(ids)
    assert shapes == [(1, 3)] + [(1, 3, 8)] * 3 + [(1, 3, 11)]
    changed, _ = model(torch.tensor([[1, 2, 4], [5, 2, 3]]))
    torch.testing.assert_close(y[0, :2], changed[0, :2])
    assert not torch.allclose(y[0, -1], changed[1, -1])
    for t in (1, 2, 3):
        last, _ = model(ids[:, :t], last_only=True)
        torch.testing.assert_close(last, y[:, t - 1 : t])
    print(shapes, y[0, -1])
