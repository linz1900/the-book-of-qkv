import json, random, torch, numpy as np, pytest
from transformers import TrainerState
from solution import MonitoringCallback

def test_checkpoint_uses_real_state_and_model(tmp_path):
    c=MonitoringCallback(str(tmp_path))
    model=torch.nn.Linear(2,1)
    state=TrainerState(global_step=5, is_world_process_zero=True)
    c._save_last_good_checkpoint(None,state,model)
    root=tmp_path/"last_good_checkpoint_step_0"
    torch.testing.assert_close(torch.load(root/"pytorch_model.bin"),model.state_dict())
    assert json.loads((root/"trainer_state.json").read_text())["global_step"]==5
    assert json.loads((root/"metadata.json").read_text())["captured_step"]==5
    rng=torch.load(root/"rng_state.pth")
    assert rng["python"]==random.getstate()
    assert rng["numpy"]["keys"]==np.random.get_state()[1].tolist()

def test_save_failure_preserves_original(tmp_path,monkeypatch):
    c=MonitoringCallback(str(tmp_path))
    c.step_start_time=0.
    def fail(*args): raise RuntimeError("metrics")
    def save(*args): raise OSError("disk")
    monkeypatch.setattr(c,"_get_peak_memory",fail)
    monkeypatch.setattr(c,"_save_last_good_checkpoint",save)
    with pytest.raises(RuntimeError,match="metrics"):c.on_step_end(None,TrainerState(),None)

def test_weights_from_previous_step(tmp_path,monkeypatch):
    c=MonitoringCallback(str(tmp_path))
    state=TrainerState(global_step=2,is_world_process_zero=True)
    model=torch.nn.Linear(2,1)
    old=model.weight.detach().clone()
    c.on_step_begin(None,state,None,model=model)
    c.on_step_end(None,state,None,model=model)
    with torch.no_grad():model.weight.fill_(8)
    def fail(*args):raise OSError("bad metric")
    monkeypatch.setattr(c,"_get_peak_memory",fail)
    state.global_step=3
    c.on_step_begin(None,state,None,model=model)
    with pytest.raises(OSError):c.on_step_end(None,state,None,model=model)
    root=tmp_path/"last_good_checkpoint_step_2"
    assert json.loads((root/"trainer_state.json").read_text())["global_step"]==2
    torch.testing.assert_close(torch.load(root/"pytorch_model.bin")["weight"],old)
