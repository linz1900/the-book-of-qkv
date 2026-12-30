from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x = images(0.3, 0.1)
for width in range(3):
    recon = compress(x, width)
    error = (recon - x).square().mean().item()
    assert abs(error - [0.10, 0.01, 0.0][width]) < 1e-12
    print(width, recon[0].view(2, 2), error)
assert torch.allclose(compress(x, 1)[0], compress(x, 1)[1])
swapped = images(0.1, 0.3)
assert not torch.allclose(compress(swapped, 1)[0], compress(swapped, 1)[1])
