from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

gpu = cuda is not None and cuda.is_available() and not config.ENABLE_CUDASIM
for n in (0, 1, 255, 256, 257, 513):
    x = np.arange(n, dtype=np.float32)
    y = np.full_like(x, 3.0)
    out, blocks = add_checked(x, y, gpu)
    assert blocks == (n + 255) // 256
    assert out[-1] == -999.0
    np.testing.assert_array_equal(out[:-1], x + y)
    if n == 257:
        assert blocks == 2 and out[256] == 259
print("CUDA kernel" if gpu else "CPU index check")
