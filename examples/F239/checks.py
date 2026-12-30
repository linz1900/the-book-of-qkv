from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

out, host, gaps = timeline()
# A constant input a multiplies each weight column sum by 1 - .02*a**2 per step.
expected = 3 * (1 - 0.02) * (1 - 0.02 * 4)
torch.testing.assert_close(
    out, torch.full((128, 128), expected), rtol=0.002, atol=0.001
)
assert all(len(values) == 3 for values in host.values())
assert host["fetch"][1] >= 12
assert len(gaps) == (2 if torch.cuda.is_available() else 0)
print("host ranges ms", host)
print("CUDA stream gaps ms", gaps if gaps else "unavailable")
