from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import math

alphabet = "|rainsow!"
model, single = fit(["rain|"], alphabet, cpu)
x, y = batch(["rain|"], alphabet)
assert torch.equal(model(x).argmax(-1), y)
assert single[-1][2] < 0.02
texts = ["rain|", "rain!|", "snow|", "snow!|"]
x, y = batch(texts, alphabet)
assert (y == 0).sum() == 4 and (y == -100).sum() == 2
model, logs = fit(texts, alphabet, cpu)
assert [cnt for _, cnt, _ in logs] == [18, 18, 18]
assert 4 * math.log(2) / 18 - 1e-5 <= logs[-1][2] < logs[0][2]
assert logs[-1][2] < 0.25
print("step, tokens, nats/token", single, logs)
