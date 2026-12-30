from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for stage, expected in enumerate([128, 56, 44, 32]):
    states = ownership(stage)
    assert all(resident_bytes(s) == expected for s in states)
    for rank, state in enumerate(states):
        print(stage, rank, state)
    for key in states[0]:
        covered = [idx for state in states for idx in state[key]]
        assert set(covered) == set(range(8))
assert ownership(2)[3]["parameters"] == tuple(range(8))
assert ownership(2)[3]["gradients"] == (6, 7)
assert ownership(3)[0]["parameters"] == (0, 1)
