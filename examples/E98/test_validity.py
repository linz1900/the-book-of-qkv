import torch
import pytest
from solution import CrossAdapter


def test_nonzero_gate_only_one_visible_and_one_empty_sample():
    model = CrossAdapter(1, 2, gate=.2)
    with torch.no_grad():
        for p in model.attn.parameters():
            p.fill_(1.)
    x = torch.arange(6.).reshape(2, 3, 1).requires_grad_()
    visual = torch.ones(2, 5, 2, requires_grad=True)
    valid = torch.zeros((2, 5), dtype=torch.bool)
    valid[0, 0] = True
    y = model(x, visual, valid)
    torch.testing.assert_close(y[0], x[0]+.4)
    assert torch.equal(y[1], x[1])
    y.sum().backward()
    assert visual.grad[1].count_nonzero() == 0
    assert visual.grad[0, 1:].count_nonzero() == 0
    torch.testing.assert_close(visual.grad[0, 0], torch.tensor([.6, .6]))
    with pytest.raises(ValueError):
        model(x, visual, valid[:, None, :].expand(-1, 3, -1))


def test_all_empty_and_zero_gate_behave_differently_in_backward():
    m = CrossAdapter(1, 1)
    with torch.no_grad():
        for p in m.attn.parameters():
            p.fill_(1.)
    x = torch.ones(1, 1, 1, requires_grad=True)
    v = torch.ones(1, 1, 1, requires_grad=True)
    m(x, v, torch.zeros(1, 1, dtype=torch.bool)).sum().backward()
    assert v.grad is None and m.gate.grad is None
    m(x, v).sum().backward()
    assert v.grad.item() == 0 and m.gate.grad.item() == 1
