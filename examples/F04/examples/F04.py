pred, truth = [5, 1], [3, 3]
assert len(pred) == len(truth) > 0
e = [p-y for p, y in zip(pred, truth)]
mae = sum(abs(v) for v in e) / len(e)
mse = sum(v*v for v in e) / len(e)
assert (mae, mse) == (2, 4)
print(mae, mse)
