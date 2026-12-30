from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

q = np.array([1.0, 2.0])
k = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [0.0, 0.0], [1.0, 2.0]])
v = np.array([[2.0, 1.0], [0.0, 4.0], [-1.0, 3.0], [5.0, 2.0], [2.0, 0.0]])
kp = np.full((3, 2, 2), np.nan)
vp = np.full_like(kp, np.nan)
table = [2, 0, 1]
for i, (key, value) in enumerate(zip(k, v)):
    physical, slot = table[i // 2], i % 2
    kp[physical, slot], vp[physical, slot] = key, value
s = scores(q, k, 0)
w = np.exp(s - s.max())
ref = (w / w.sum()) @ v
out = paged(q, kp, vp, table, 5)
assert np.isfinite(out).all()
np.testing.assert_allclose(out, ref, rtol=1e-12)
assert not np.allclose(paged(q, kp, vp, [0, 2, 1], 5), ref)
np.testing.assert_allclose(paged(q, kp, vp, table, 1), v[0])
print(out, ref)
