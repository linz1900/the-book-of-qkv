import pytest
import torch
from transformers import TrainerState
from solution import MonitoringCallback


def test_metrics_write_does_not_commit_step_100(tmp_path, monkeypatch):
    cb = MonitoringCallback(str(tmp_path))
    model = torch.nn.Linear(1, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    state = TrainerState(global_step=99)
    with torch.no_grad():
        model.weight.fill_(1)
    cb.on_step_begin(None, state, None)
    cb.on_step_end(None, state, None, model=model, optimizer=opt)

    def fail():
        raise OSError("metric write")

    monkeypatch.setattr(cb, "_save_metrics", fail)
    state.global_step = 100
    cb.on_step_begin(None, state, None)
    with torch.no_grad():
        model.weight.fill_(7)
    with pytest.raises(OSError, match="metric write"):
        cb.on_step_end(None, state, None, model=model, optimizer=opt)
    assert [m.step for m in cb.step_metrics] == [99]
    restored = torch.nn.Linear(1, 1, bias=False)
    state = cb.restore_checkpoint(tmp_path / "last_good_checkpoint_step_99",
                                  restored, torch.optim.SGD(restored.parameters(), lr=.1))
    assert state.global_step == 99 and restored.weight.item() == 1
    import json
    snapshot = tmp_path / "last_good_checkpoint_step_99"
    marker = snapshot / "metadata.json"
    metadata = json.loads(marker.read_text())
    metadata["captured_step"] = 100
    marker.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="step"):
        cb.restore_checkpoint(snapshot, restored, torch.optim.SGD(restored.parameters(), lr=.1))
