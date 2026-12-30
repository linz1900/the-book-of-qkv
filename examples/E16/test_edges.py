import torch
from solution import create_causal_mask, apply_attention_mask


def test_singleton_axes_and_numeric_mask():
    assert not create_causal_mask(1).item()
    mask = create_causal_mask(1, torch.tensor([[False], [True]]))
    assert mask.shape == (2, 1, 1, 1) and mask.flatten().tolist() == [False, True]
    table = create_causal_mask(2, dtype=torch.float32)
    scores = torch.zeros_like(table)
    wrong = (scores + table).softmax(-1)
    right = apply_attention_mask(scores, table, -torch.inf).softmax(-1)
    assert .73 < wrong[0, 0, 0, 1] < .74
    assert right[0, 0, 0].tolist() == [1., 0.]
