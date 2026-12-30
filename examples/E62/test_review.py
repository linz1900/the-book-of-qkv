from test_regression import tiny
from solution import MultiTurnDialogueWithSystemPrompt
import pytest

def test_reset_and_failed_call_preserve_only_history(monkeypatch):
    m, t = tiny()
    d = MultiTurnDialogueWithSystemPrompt(m, t, "a b c", 16)
    d.reset()
    info = d.get_cache_info()
    assert info["history_length"] == info["current_length"] == 3
    assert info["cache_length"] == 0
    d.add_turn("d", 1)
    before = d.get_cache_info()
    assert before["history_length"] == before["cache_length"] == 5
    with monkeypatch.context() as patch:
        def fail(**kwargs):
            raise RuntimeError("interrupted")
        patch.setattr(m, "forward", fail)
        with pytest.raises(RuntimeError):
            d.add_turn("e", 1)
    assert d.get_cache_info()["history_length"] == 5
    assert d.get_cache_info()["cache_length"] == 0
    d.add_turn("e", 1)
    assert d.get_cache_info()["cache_length"] == 7
