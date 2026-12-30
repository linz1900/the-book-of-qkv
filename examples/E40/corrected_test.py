"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from eval_script_private.py
def test_vanishing_gradient_detection():
    """Test vanishing gradient detection"""
    analyzer = RoPEGradientAnalyzer(head_dim=64, detect_anomalies=True)

    batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
    q_grad = torch.full((batch, num_heads, seq_len, head_dim), 1e-10)  # Very small
    k_grad = torch.randn(batch, num_heads, seq_len, head_dim)
    position_ids = torch.randint(0, 100, (batch, seq_len))

    stats = analyzer.analyze_backward(q_grad, k_grad, position_ids)

    assert stats["q_grad_norm"] == pytest.approx(8192**0.5 * 1e-10)
    assert stats["q_grad_norm"] < 1e-7
    assert stats["has_issues"]
    assert any("Vanishing" in anomaly for anomaly in stats["anomalies"])
    larger = analyzer.analyze_backward(q_grad * 100, k_grad, position_ids)
    assert larger["q_grad_norm"] > 1e-7
    assert not any("Vanishing" in s for s in larger["anomalies"])
