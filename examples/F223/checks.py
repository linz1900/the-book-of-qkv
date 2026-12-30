from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

betas = [0.1, 0.2, 0.3, 0.4]
expected, chain, direct = compare(betas, 3)
assert abs(expected[1].item() - 0.496) < 1e-10
assert (chain - expected).abs().max() < 0.015
assert (direct - expected).abs().max() < 0.015
assert compare(betas, 0)[2].tolist() == [2.0, 0.0]
print(expected, chain, direct)
