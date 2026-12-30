"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from test_case_public.py
def test_basic_fifo_eviction():
    """Test basic FIFO eviction"""
    cache = StreamingKVCache(
        num_heads=2,
        head_dim=2,
        max_tokens=5,
        eviction_policy='fifo',
        num_protected_start=0,
        num_protected_end=0,
        dtype=torch.float32
    )

    # Fill cache
    keys = torch.arange(20).view(1, 2, 5, 2).float()
    values = torch.arange(20).view(1, 2, 5, 2).float()
    cache.append(keys, values)

    assert cache.current_size == 5

    # Append one more (should evict oldest)
    new_k = torch.full((1, 2, 1, 2), 100.0)
    new_v = torch.full((1, 2, 1, 2), 200.0)
    evicted = cache.append(new_k, new_v)

    assert evicted == 1
    kept_k, kept_v = cache.get_kv()
    assert torch.equal(kept_k, torch.cat([keys[:, :, 1:], new_k], dim=2))
    assert torch.equal(kept_v, torch.cat([values[:, :, 1:], new_v], dim=2))
    assert cache.current_size == 5
