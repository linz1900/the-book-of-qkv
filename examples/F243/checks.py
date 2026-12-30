from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

n = 257
for s in (1, 2, 4, 8):
    indices = [offset(n, s, r) + np.arange(n) * s for r in range(8)]
    assert max(row[-1] for row in indices) < 8 * n
    assert len(np.unique(np.concatenate(indices))) == 8 * n
    assert len({i * s * 4 // 32 for i in range(32)}) == 4 * s
if cuda is not None and cuda.is_available() and not config.ENABLE_CUDASIM:
    print("CUDA effective GB/s", gpu_rates())
else:
    print("CPU index check only")
