from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

from math import log

m = ppo_round()
a, b = m["passes"]
assert a == dict(approx_kl=0.0, clipfrac=0.0, max_move=0.0)
assert b["approx_kl"] > 0 and b["clipfrac"] == 1.0
assert abs(m["kl_ref"] - 0.5 * log(0.25 / 0.24)) < 1e-6
assert m["p_first"] > 0.5 and 0 < m["raw"] < 1
assert abs(m["target"] - m["value"]) < 1e-6
print(m)
