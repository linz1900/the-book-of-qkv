"""Exercise actual updates, independent objects and Trainer's own resume path."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Trainer, TrainerState, TrainingArguments

from solution import MonitoringCallback


def build():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    return model, optimizer, scheduler


def update(model, optimizer, scheduler):
    inputs = torch.rand(4, 2) * random.random() + np.random.random()
    optimizer.zero_grad()
    model(inputs).square().mean().backward()
    optimizer.step()
    scheduler.step()
    return inputs


def test_replay_matches_uninterrupted_update(tmp_path, monkeypatch):
    callback = MonitoringCallback(str(tmp_path))
    model, optimizer, scheduler = build()
    state = TrainerState(global_step=0)
    components = dict(model=model, optimizer=optimizer, lr_scheduler=scheduler)
    callback.on_train_begin(None, state, None, **components)
    callback.on_step_begin(None, state, None)
    update(model, optimizer, scheduler)
    state.global_step = 1
    callback.on_step_end(None, state, None, **components)

    # The next optimizer step mutates its moments and parameters in place.
    callback.on_step_begin(None, state, None)
    expected = update(model, optimizer, scheduler)
    state.global_step = 2

    def fail():
        raise RuntimeError("metric failed")

    monkeypatch.setattr(callback, "_get_peak_memory", fail)
    with pytest.raises(RuntimeError, match="metric failed"):
        callback.on_step_end(None, state, None, **components)

    root = tmp_path / "last_good_checkpoint_step_1"
    fresh = build()
    restored = MonitoringCallback(str(tmp_path)).restore_checkpoint(root, *fresh)
    assert restored.global_step == 1
    torch.testing.assert_close(update(*fresh), expected, rtol=0, atol=0)
    for new, original in zip(fresh, (model, optimizer, scheduler)):
        torch.testing.assert_close(new.state_dict(), original.state_dict(), rtol=0, atol=0)


def test_keyboard_interrupt_before_first_update(tmp_path):
    callback = MonitoringCallback(str(tmp_path))
    model, optimizer, scheduler = build()
    trainer = SimpleNamespace(model=model, args=None, state=TrainerState())
    original = model.weight.detach().clone()
    with pytest.raises(KeyboardInterrupt), callback.protect(trainer):
        callback.on_train_begin(None, trainer.state, None, model=model,
                                optimizer=optimizer, lr_scheduler=scheduler)
        update(model, optimizer, scheduler)
        raise KeyboardInterrupt()
    root = tmp_path / "last_good_checkpoint_step_0"
    assert json.loads((root / "metadata.json").read_text())["snapshot_kind"] == "train_begin"
    state = callback.restore_checkpoint(root, model, optimizer, scheduler)
    assert state.global_step == 0 and not optimizer.state
    torch.testing.assert_close(model.weight, original)


def test_train_end_error_writes_last_success(tmp_path, monkeypatch):
    callback = MonitoringCallback(str(tmp_path))
    model, optimizer, scheduler = build()
    state = TrainerState(global_step=1)
    callback.on_step_begin(None, state, None)
    update(model, optimizer, scheduler)
    callback.on_step_end(None, state, None, model=model,
                         optimizer=optimizer, lr_scheduler=scheduler)

    def fail():
        raise OSError("metrics output failed")

    monkeypatch.setattr(callback, "_save_metrics", fail)
    with pytest.raises(OSError, match="metrics output failed"):
        callback.on_train_end(None, state, None, model=model)
    assert (tmp_path / "last_good_checkpoint_step_1" / "optimizer.pt").is_file()


def test_reject_incomplete_recovery(tmp_path):
    callback = MonitoringCallback(str(tmp_path))
    model, optimizer, _ = build()
    callback._save_last_good_checkpoint(None, TrainerState(), model)
    with pytest.raises(ValueError, match="model/optimizer"):
        callback.restore_checkpoint(tmp_path / "last_good_checkpoint_step_0", model, optimizer)


class TinyModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.fc = torch.nn.Linear(2, 1)
        self.fail = fail
        self.batches = []

    def forward(self, x, labels):
        x = x + torch.rand_like(x) + random.random() + np.random.random()
        self.batches.append(x.clone())
        if self.fail and len(self.batches) == 3:
            raise RuntimeError("failure inside forward")
        y = self.fc(x)
        return {"loss": (y - labels).square().mean(), "logits": y}


def test_real_trainer_recovers_forward_failure(tmp_path):
    # Hold model initialization and the planned number of steps constant.
    dataset = [{"x": [i * 0.1, i * 0.2], "labels": [0.5]} for i in range(8)]

    def make_trainer(folder, fail=False):
        torch.manual_seed(10)
        cb = MonitoringCallback(str(folder))
        args = TrainingArguments(
            output_dir=str(folder), use_cpu=True, max_steps=4,
            per_device_train_batch_size=2, learning_rate=0.01, seed=42,
            report_to=[], disable_tqdm=True, save_strategy="no", logging_strategy="no",
        )
        trainer = Trainer(model=TinyModel(fail), args=args, train_dataset=dataset, callbacks=[cb])
        return trainer, cb

    reference, _ = make_trainer(tmp_path / "uninterrupted")
    reference.train()
    broken, callback = make_trainer(tmp_path / "broken", fail=True)
    with pytest.raises(RuntimeError, match="inside forward"), callback.protect(broken):
        broken.train()

    root = tmp_path / "broken" / "last_good_checkpoint_step_2"
    assert json.loads((root / "metadata.json").read_text())["resumable"]
    resumed, guard = make_trainer(tmp_path / "resumed")
    with guard.protect(resumed):
        result = resumed.train(resume_from_checkpoint=str(root))
    assert result.global_step == 4
    torch.testing.assert_close(resumed.model.batches, reference.model.batches[2:], rtol=0, atol=0)
    for name in ("model", "optimizer", "lr_scheduler"):
        torch.testing.assert_close(getattr(resumed, name).state_dict(),
                                   getattr(reference, name).state_dict(), rtol=0, atol=0)
