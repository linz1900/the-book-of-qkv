from solution import MultiTurnDialogueWithSystemPrompt
from test_regression import tiny
import pytest

def test_system_prefix_supplies_initial_context():
    m, t = tiny()
    with pytest.raises(ValueError):
        MultiTurnDialogueWithSystemPrompt(m, t, "", 8).add_turn("", 0)
    d = MultiTurnDialogueWithSystemPrompt(m, t, "a b", 8)
    assert d.add_turn("", 0) == ""
    assert d.get_cache_info()["cache_length"] == 2
