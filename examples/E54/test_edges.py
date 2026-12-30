import pytest
import torch
from solution import Loop


def test_snapshot_survives_live_commit_and_repeated_resume():
    def fresh():
        layer = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(layer.weight)
        return Loop(layer, 2)

    batches = [(torch.ones(1, 1), torch.tensor([[-4.]])),
               (torch.ones(3, 1), torch.zeros(3, 1))]
    original = fresh()
    original.run(batches, stop=1)
    saved = original.save()
    for loop in (original, fresh(), fresh()):
        if loop is not original:
            loop.load(saved)
        loop.run(batches)
        w = loop.model.weight
        assert w.item() == pytest.approx(-.2)
        assert loop.opt.state[w]["momentum_buffer"].item() == 2
        assert saved["grads"][0].item() == 8
        assert saved["model"]["weight"].item() == 0
        assert saved["items"] == 1 and saved["log"] == []
