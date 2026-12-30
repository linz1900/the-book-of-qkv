import pytest
import torch
from torch import nn
from solution import process_interleaved_batch


def test_balanced_total_cannot_hide_wrong_row():
    ids = torch.tensor([[99, 99], [0, 7]])
    a = torch.tensor([2., 3.]).reshape(2, 1, 1)
    b = torch.tensor([4., 5., 6.]).reshape(3, 1, 1)
    text = nn.Embedding.from_pretrained(torch.arange(10., 18.)[:, None])
    calls = []

    def encode(x):
        calls.append(x.shape[1])
        return x.flatten(2)

    def process(rows):
        return process_interleaved_batch(ids, rows, 99, encode, nn.Identity(), text,
                                         attention_mask=torch.ones_like(ids))

    y, mask = process([[a, b], []])
    assert y[..., 0].tolist() == [[2, 3, 4, 5, 6], [10, 17, 0, 0, 0]]
    assert mask.tolist() == [[1] * 5, [1, 1, 0, 0, 0]]
    assert calls == [2, 3]
    calls.clear()
    with pytest.raises(ValueError):
        process([[a], [b]])
    assert not calls
