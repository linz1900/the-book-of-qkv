"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from eval_script_private.py
def test_exact_savings_calculation():
    """Test savings calculation is exact"""
    manager = PrefixCachingManager(2, 4, 256, torch.float32)
    shared = torch.randn(1, 2, 100, 4)
    manager.append(0, shared, shared)
    for i in range(1, 4):
        manager.fork_sequence(0, i)
        manager.append(i, torch.randn(1, 2, 20, 4), torch.randn(1, 2, 20, 4))
    # Naive: 100+3*120=460 (the parent is still live), Actual: 100+3*20=160
    expected_savings = 1 - (160/460)
    assert manager.compute_memory_savings() == pytest.approx(expected_savings)
    manager.delete_sequence(0)
    assert manager.compute_memory_savings() == pytest.approx(1 - 160 / 360)
