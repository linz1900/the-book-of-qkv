"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from test_case_public.py
def test_prune_tokens():
    cache = CompressedKVCache(2, 4, 64, torch.float32)
    keys = torch.zeros(1, 2, 20, 4)
    cache.append(keys, keys, method='prune', importance_threshold=0.5, keep_recent=5)
    k, v = cache.get_kv()
    assert k.shape == v.shape == (1, 2, 5, 4)
    # The first two strong keys and the latest five entries survive.
    cache = CompressedKVCache(2, 4, 64, torch.float32)
    keys[:, :, :2] = 1
    values = torch.arange(keys.numel()).reshape_as(keys).float()
    cache.append(keys, values, method="prune", importance_threshold=0.5, keep_recent=5)
    k, v = cache.get_kv()
    keep = [0, 1, 15, 16, 17, 18, 19]
    assert torch.equal(k, keys[:, :, keep])
    assert torch.equal(v, values[:, :, keep])


# Adapted from test_case_public.py
def test_compression_stats():
    cache = CompressedKVCache(2, 4, 64, torch.float32)
    keys = torch.zeros(1, 2, 20, 4)
    cache.append(keys, keys, method='prune', importance_threshold=0.1, keep_recent=5)
    stats = cache.get_compression_stats()
    assert stats['original_tokens'] == 20 and stats['compressed_tokens'] == 5
    assert stats['compression_ratio'] == pytest.approx(4.0)


# Adapted from eval_script_private.py
def test_high_compression_ratio():
    cache = CompressedKVCache(2, 16, 128, torch.float32)
    keys = torch.zeros(1, 2, 100, 16)
    cache.append(keys, keys, method='prune', importance_threshold=0.2, keep_recent=10)
    stats = cache.get_compression_stats()
    assert stats['compression_ratio'] == pytest.approx(10.0)
    # The same threshold must allow a batch with no weak keys.
    untouched = CompressedKVCache(2, 16, 128, torch.float32)
    strong = torch.ones_like(keys)
    untouched.append(strong, strong, method="prune", importance_threshold=0.2, keep_recent=10)
    assert untouched.get_compression_stats()["compression_ratio"] == 1.0
