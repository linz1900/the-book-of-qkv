import pytest
import torch
from solution import Loop


def test_reject_fractional_and_boolean_controls_before_update():
    model = torch.nn.Linear(1,1)
    x = torch.ones(1,1)
    for invalid in (True,False,.5,1.):
        with pytest.raises(ValueError):
            Loop(model, invalid)
        loop = Loop(model,2)
        with pytest.raises(ValueError):
            loop.run([(x,x)],stop=invalid)
        assert loop.cursor == loop.step == loop.pending == 0
        assert all(p.grad is None for p in model.parameters())
        with pytest.raises(ValueError):
            loop.load(dict(loop.save(),cursor=invalid))
