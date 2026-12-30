from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

model, trace = pretrain()
assert len(trace) == 60 and sum(trace[-10:]) < sum(trace[:10])
with TemporaryDirectory() as tmp:
    save_baseline(tmp, model, trace)
    restored, report = load_baseline(tmp)
assert report["loss_before_update"] == trace
x = encode(["abc", "bca"])
assert torch.equal(model(x)[0], restored(x)[0])
assert model(x)[0].shape == (2, 3, 4)
print(report["environment"], [(i + 1, trace[i]) for i in [0, 14, 29, 44, 59]])
