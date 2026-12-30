"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from test_case_public.py
def test_auto_eviction():
    """Test automatic eviction when quota exceeded"""
    manager = MultiLayerKVCacheManager(
        num_layers=1,
        num_heads=2,
        head_dim=4,
        memory_budget_gb=10*64/2**30,
        allocation_policy='uniform',
        dtype=torch.float32,
        batch_size=1
    )

    # Append many times to trigger eviction
    for _ in range(10):
        keys = torch.randn(1, 2, 5, 4)
        values = torch.randn(1, 2, 5, 4)
        manager.append(0, keys, values)

    # 50 tokens written to a window of 10.
    stats = manager.get_statistics()
    assert stats['total_evictions'] == 40
    assert stats['layer_stats'][0]['current_seq_len'] == 10
    cached_k, cached_v = manager.get_kv(0)
    assert torch.equal(cached_k[:, :, -5:], keys)
    assert torch.equal(cached_v[:, :, -5:], values)


# Adapted from test_case_public.py
def test_adaptive_rebalancing():
    """Test adaptive policy rebalances based on access patterns"""
    manager = MultiLayerKVCacheManager(
        num_layers=4,
        num_heads=2,
        head_dim=4,
        memory_budget_gb=0.05,
        allocation_policy='adaptive',
        dtype=torch.float32,
        batch_size=1
    )

    # Access layer 0 much more than others
    for _ in range(90):
        keys = torch.randn(1, 2, 2, 4)
        values = torch.randn(1, 2, 2, 4)
        manager.append(0, keys, values)

    # Access layer 1 a few times
    for step in range(10):
        if step == 9:
            assert manager.get_statistics()['rebalance_count'] == 0
        keys = torch.randn(1, 2, 2, 4)
        values = torch.randn(1, 2, 2, 4)
        manager.append(1, keys, values)

    # Check if rebalancing happened
    stats = manager.get_statistics()
    assert stats['total_accesses'] == 100 and stats['rebalance_count'] == 1
    quotas = [manager.get_layer_quota(i) for i in range(4)]
    assert quotas[0] > quotas[1] > 0
    assert sum(quotas) * 64 <= manager.memory_budget_bytes


# Adapted from eval_script_private.py
def test_sequential_layer_filling():
    """Test filling layers sequentially doesn't violate budget"""
    manager = MultiLayerKVCacheManager(
        num_layers=10,
        num_heads=4,
        head_dim=16,
        memory_budget_gb=10*100*256/2**30,
        allocation_policy='uniform',
        dtype=torch.float16,
        batch_size=1
    )

    # Fill each layer to quota
    for layer_idx in range(10):
        for _ in range(20):
            keys = torch.randn(1, 4, 5, 16, dtype=torch.float16)
            values = torch.randn(1, 4, 5, 16, dtype=torch.float16)
            manager.append(layer_idx, keys, values)

    # Total memory should be at budget
    used_memory = manager.get_memory_usage()
    assert used_memory == manager.memory_budget_gb == 256000 / 2**30
    assert manager.get_statistics()['total_evictions'] == 0


# Adapted from eval_script_private.py
def test_very_small_quota_per_layer():
    """Test with very small quota per layer (forces frequent eviction)"""
    manager = MultiLayerKVCacheManager(
        num_layers=8,
        num_heads=2,
        head_dim=4,
        memory_budget_gb=8*6*64/2**30,
        allocation_policy='uniform',
        dtype=torch.float32,
        batch_size=1
    )

    # Each layer gets very few tokens
    for layer_idx in range(8):
        for _ in range(10):
            keys = torch.randn(1, 2, 3, 4)
            values = torch.randn(1, 2, 3, 4)
            manager.append(layer_idx, keys, values)

    # Should have many evictions
    stats = manager.get_statistics()
    assert stats['total_evictions'] == 8 * (30 - 6)
    for layer_idx in range(8):
        layer = stats['layer_stats'][layer_idx]
        assert layer['current_seq_len'] == 6 and layer['eviction_count'] == 24


# Adapted from eval_script_private.py
def test_memory_efficiency_metric():
    """Test memory efficiency calculation"""
    manager = MultiLayerKVCacheManager(
        num_layers=2,
        num_heads=2,
        head_dim=4,
        memory_budget_gb=2*200*64/2**30,
        allocation_policy='uniform',
        dtype=torch.float32,
        batch_size=1
    )

    # Fill to near capacity
    for layer_idx in range(2):
        for _ in range(20):
            keys = torch.randn(1, 2, 10, 4)
            values = torch.randn(1, 2, 10, 4)
            manager.append(layer_idx, keys, values)

    stats = manager.get_statistics()

    assert stats['memory_efficiency'] == pytest.approx(1.0)
    manager.clear_layer(1)
    assert manager.get_statistics()['memory_efficiency'] == pytest.approx(0.5)


# Adapted from eval_script_private.py
def test_layer_utilization_tracking():
    """Test per-layer utilization tracking"""
    manager = MultiLayerKVCacheManager(
        num_layers=3,
        num_heads=2,
        head_dim=4,
        memory_budget_gb=3*150*64/2**30,
        allocation_policy='uniform',
        dtype=torch.float32,
        batch_size=1
    )

    # Fill layer 0 completely
    for _ in range(30):
        keys = torch.randn(1, 2, 5, 4)
        values = torch.randn(1, 2, 5, 4)
        manager.append(0, keys, values)

    # Partially fill layer 1
    for _ in range(5):
        keys = torch.randn(1, 2, 5, 4)
        values = torch.randn(1, 2, 5, 4)
        manager.append(1, keys, values)

    stats = manager.get_statistics()

    # A missing layer is a failure, even if the other layer is correct.
    assert stats['layer_stats'][0]['utilization'] == pytest.approx(1.0)
    assert stats['layer_stats'][1]['utilization'] == pytest.approx(25/150)
    assert stats['memory_efficiency'] == pytest.approx(175/450)
