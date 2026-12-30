import math

import torch
from solution import diverse_beam_search


def test_frozen_pad_is_not_another_eos_vote():
    logits = torch.full((1, 100), -torch.inf)
    logits[0, 1:3] = torch.tensor([3., 4.])
    paths, scores = diverse_beam_search(logits, 2, 2, 2., 3, 2., 2, 2)
    assert paths.tolist() == [[[2, 2, 2], [1, 2, 2]]]
    a = math.log1p(math.exp(-1))
    torch.testing.assert_close(scores, torch.tensor([[-a, (-1 - 2 * a) / 4]]))
