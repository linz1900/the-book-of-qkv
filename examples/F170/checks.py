from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for x in ("2.3", "2.290", "2.31", "+02.3000"):
    assert verify("FINAL=" + x, "2.30") == (x, "correct")
assert verify("FINAL=2.3101", "2.30")[1] == "wrong"
assert verify("FINAL=2.31", "2.30", "0")[1] == "wrong"
for x in (None, "", "FINAL="):
    assert verify(x, "2.30")[1] == "missing"
for x in ("NaN", "Inf", "-Infinity", "2\nFINAL=2.30", "2.3e0"):
    assert verify("FINAL=" + x, "2.30")[1] == "invalid"
print(verify("FINAL=2.31", "2.30"))
