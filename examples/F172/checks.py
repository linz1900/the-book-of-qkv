from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert weak("FINAL=142", 42) and not strict("FINAL=142", 42)
assert strict("FINAL=+042", 42)
for gold in (42, 7, -3):
    cases = challenge(gold)
    assert all(weak(case, gold) for case in cases)
    assert not any(strict(case, gold) for case in cases)
    assert strict(f"FINAL={gold}", gold)
    print(gold, len(cases), "false positives removed")
