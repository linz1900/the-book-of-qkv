from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

x0 = torch.full((8, 8), -1.0)
x0[1:7, 3:5] = 1
frames = diffuse(x0, [0.2] * 16, 7)
assert torch.equal(frames, diffuse(x0, [0.2] * 16, 7))
assert torch.equal(diffuse(x0, [0.0], 7)[1], x0)
assert not torch.equal(frames[1], frames[2])
strip = snapshot(frames, [0, 2, 4, 8, 16])
assert strip.shape == (8, 40)
print(strip)  # save_pgm(strip, "noise.pgm") to view the images
