from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

print("rows batch density nnz dense_us csr_us speedup")
for rows, batch in [(64, 1), (512, 1), (512, 64)]:
    for density in (0.5, 0.02):
        nnz, dense, csr, ratio = compare(rows, batch, density)
        assert 0 < nnz < rows * 256
        assert dense > 0 and csr > 0 and ratio > 0
        print(
            rows,
            batch,
            density,
            nnz,
            round(dense, 2),
            round(csr, 2),
            round(ratio, 2),
        )
assert ratio == dense / csr
