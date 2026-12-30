import torch
from solution import MultimodalTokenBudgetAllocator


def test_zero_sum_only_after_saturation():
    allocator = MultimodalTokenBudgetAllocator({"image": 1, "video": 1, "audio": 1}, 7, 1)
    supplied = {"image": 2, "video": 6, "audio": 6}
    scores = {"audio": 0, "video": 0, "image": 10}
    for order in [supplied, dict(reversed(list(supplied.items())))]:
        quotas = allocator.allocate_budget(scores, order)
        assert quotas == {"image": 2, "video": 3, "audio": 2}
    features = torch.tensor([0., 2., 4., 10., 14., 18.]).reshape(1, 6, 1)
    audio = allocator.resample_features(features, quotas["audio"])
    assert audio.flatten().tolist() == [2., 14.]


def test_scalar_cannot_supply_a_batch_axis():
    import pytest
    alloc = MultimodalTokenBudgetAllocator({"image": 1}, 7, 1)
    for fn in (alloc.forward, alloc.forward_individual):
        with pytest.raises(ValueError):
            fn({"image": torch.tensor(1.)})
