import pytest
from solution import Gate, Rule, blacklist


def test_priority_and_denominator():
    h = blacklist("H1", "quarantine", ["hold"])
    c = blacklist("C1", "review", ["check"])
    e = Rule("E1", "review", lambda words: not words)
    rows = [(7, "Check, (hold)!"), (8, "household"), (9, "?"), (10, "ＣＨＥＣＫ check")]
    old, new = Gate("v3", [h, c, e]), Gate("v4", [c, h, e])
    for gate in (old, new):
        stream = gate.filter(rows)
        assert next(stream) == rows[1]
        assert len(gate.log) == 2
        assert list(stream) == []
        assert sum(gate.decisions.values()) == 4
    assert old.hits == new.hits == {"H1": 1, "C1": 2, "E1": 1}
    assert old.decisions["C1"] == 1 and new.decisions["C1"] == 2
    assert new.log[0] == (7, "v4", "C1")
    with pytest.raises(ValueError):
        blacklist("H1", "quarantine", "hold")
