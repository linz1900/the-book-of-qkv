import torch
from solution import pack


def test_real_zero_singleton_and_trailing_zero_padding():
    for first, leaky in [(0, 3.5), (6, 6.5)]:
        row = pack([[first], [7, 8]], 4)
        assert row["valid"].tolist() == [[True, True, True, False]]
        assert row["doc_ids"].tolist() == [[0, 1, 1, -1]]
        assert row["labels"].tolist() == [[-100, -100, 8, -100]]
        assert row["labels"][:, 1:].ne(-100).nonzero().tolist() == [[0, 1]]
        visible = row["allowed"][0, 0]
        assert visible[0, 0] and not visible[3].any() and not visible[:, 3].any()
        values = row["input_ids"][0].float()
        assert values[:2].mean() == leaky
        means = [values[mask].mean() for mask in visible[1:3]]
        torch.testing.assert_close(torch.stack(means), torch.tensor([7., 7.5]))
