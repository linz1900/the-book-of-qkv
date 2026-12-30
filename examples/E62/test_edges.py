import torch
from test_regression import tiny
from solution import MultiTurnDialogueWithSystemPrompt


def test_exact_window_then_rebuild(monkeypatch):
    model, tok = tiny()
    dialog = MultiTurnDialogueWithSystemPrompt(model, tok, "a b", 6)
    forward = model.forward
    calls = []

    def record(**kwargs):
        calls.append((kwargs["input_ids"].size(1), kwargs.get("past_key_values") is not None))
        return forward(**kwargs)

    monkeypatch.setattr(model, "forward", record)
    for text in ("c d e", "f", "g"):
        assert dialog.add_turn(text, 0) == ""
    assert calls == [(5, False), (1, True), (6, False)]
    assert dialog.truncation_count == 1
    assert dialog.input_ids_history.tolist() == [[2, 3, 5, 6, 7, 8]]
    for _ in range(8):
        dialog.add_turn("g " * 20 + "c d e f", 0)
    assert dialog.input_ids_history.tolist() == [[2, 3, 4, 5, 6, 7]]
    full = forward(input_ids=dialog.input_ids_history, use_cache=True).past_key_values
    for i in range(len(full)):
        for a, b in zip(full[i], dialog.past_key_values[i]):
            torch.testing.assert_close(a, b)
