from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(21)
teacher, base = Teacher(), nn.Linear(2, 3)
train, test = torch.randn(64, 2), torch.randn(128, 2)
z = teacher(train)
initial = base.weight.detach().clone()
models = {"teacher": teacher}
for name, alpha in [("hard", 0.0), ("distilled", 0.5)]:
    models[name] = fit(base, train, z.argmax(-1), (z / 2).softmax(-1), alpha)
assert torch.equal(initial, base.weight)
assert not torch.equal(models["hard"].weight, models["distilled"].weight)
y = teacher(test).argmax(-1)
for name, model in models.items():
    stats = report(model, test, y)
    assert stats["median_us"] > 0 and 0 <= stats["acc"] <= 1
    if name == "teacher":
        assert stats["acc"] == 1.0
    print(name, stats)
