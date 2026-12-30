import pytest
import torch
from torch.utils.data import DataLoader
from test_regression import Tiny
from solution import train_with_accelerate


@pytest.mark.parametrize("threshold, expected", [(100., .7), (1., .9)])
def test_incomplete_window_before_and_after_clipping(tmp_path, threshold, expected):
    model = Tiny()
    loader = DataLoader([{"input_ids": torch.tensor([g])} for g in [0, 0, 0, 0, 6]])
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.)
    logs = train_with_accelerate(model, loader, loader, opt, plan, 1, 2,
        max_grad_norm=threshold, logging_steps=1, output_dir=str(tmp_path))
    assert len(logs["learning_rates"]) == 3
    assert model.w.item() == pytest.approx(expected, abs=1e-6)
