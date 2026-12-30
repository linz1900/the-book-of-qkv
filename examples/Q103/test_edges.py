import math

import pytest
import torch
from solution import CrossModalRetrieval


def test_recall_ignores_training_candidate_mask():
    images = torch.eye(6)
    texts = images[:1].expand_as(images)
    for k in (0, 1):
        identity = torch.nn.Identity()
        model = CrossModalRetrieval(identity, identity, temperature=1., num_hard_negatives=k)
        loss, info = model.compute_retrieval_loss(images, texts)
        if k == 0:
            assert loss.item() == 0
        else:
            assert info["i2t_loss"] == pytest.approx(math.log(2))
            reverse = (math.log1p(math.exp(-1)) + 5 * math.log1p(math.e)) / 6
            assert info["t2i_loss"] == pytest.approx(reverse)
        for direction in ("i2t", "t2i"):
            for rank, expected in [(1, 1/6), (5, 5/6), (10, 1.)]:
                assert info[f"{direction}_R@{rank}"] == pytest.approx(expected)


def test_finite_nonzero_vectors_have_directions_even_at_extreme_scales():
    model = CrossModalRetrieval(torch.nn.Identity(), torch.nn.Identity())
    x = torch.tensor([[1e20, 0.], [1e-30, 0.]])
    torch.testing.assert_close(model.encode_images(x), torch.tensor([[1., 0.], [1., 0.]]))
