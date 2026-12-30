from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(197)
x = torch.randn(192, 5, 1)
y = (x.sum((1, 2)) > 0).long()
model = fit(x[:128], y[:128])
snapshot = [p.clone() for p in model.parameters()]
rows = evaluate(model, x[128:], y[128:])
assert all(torch.equal(a, b) for a, b in zip(snapshot, model.parameters()))
assert [r[0] for r in rows] == [1, 2, 3, 4, 5]
assert rows[0][3] is None and all(0 <= r[3] <= 1 for r in rows[1:])
assert all(0 <= loss < float("inf") and ms > 0 for _, loss, _, _, ms in rows)
assert rows[1][2] > 0.75
print("depth, CE, accuracy, flip rate, batch ms", *rows, sep="\n")
with torch.no_grad():
    one = model(x[128:], 1).argmax(1)
    two = model(x[128:], 2).argmax(1)
    assert rows[1][3] == (one.ne(two)).float().mean().item()
