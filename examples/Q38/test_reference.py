import pytest
import torch
import torch.nn.functional as F
from solution import TemperatureSampler

# test_top_p_nucleus_filtering moved to corrected_test.py (see ../../editorial/history/Q38.md).

def test_combined_top_k_top_p():
    """Test that top_k and top_p work together"""
    sampler = TemperatureSampler(top_k=5, top_p=0.8, seed=42)

    logits = torch.randn(2, 100)
    probs = sampler.get_probabilities(logits)

    # At most 5 tokens should be non-zero (top_k)
    non_zero = (probs > 0).sum(dim=-1)
    assert (non_zero <= 5).all()

def test_batch_processing():
    """Test sampling works correctly for batches"""
    sampler = TemperatureSampler(temperature=1.0, top_k=10, seed=42)

    batch_size = 16
    vocab_size = 1000
    logits = torch.randn(batch_size, vocab_size)

    tokens = sampler.sample(logits)

    assert tokens.shape == (batch_size,)
    assert (tokens >= 0).all() and (tokens < vocab_size).all()

# test_extreme_temperature moved to corrected_test.py (see ../../editorial/history/Q38.md).

def test_top_k_larger_than_vocab():
    """Test top_k larger than vocab size"""
    sampler = TemperatureSampler(top_k=1000, seed=42)

    logits = torch.randn(2, 100)  # vocab_size = 100
    probs = sampler.get_probabilities(logits)

    # All tokens should be kept
    non_zero = (probs > 0).sum(dim=-1)
    assert (non_zero == 100).all()

def test_top_p_edge_cases():
    """Test top_p = 1.0 (no filtering)"""
    sampler = TemperatureSampler(top_p=1.0, seed=42)

    logits = torch.randn(2, 50)
    probs = sampler.get_probabilities(logits)

    # All tokens should be kept
    non_zero = (probs > 0).sum(dim=-1)
    assert (non_zero == 50).all()

def test_probability_normalization():
    """Test that probabilities sum to 1"""
    sampler = TemperatureSampler(temperature=0.8, top_k=20, top_p=0.95, seed=42)

    logits = torch.randn(10, 500)
    probs = sampler.get_probabilities(logits)

    # Check normalization
    prob_sums = probs.sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones(10), atol=1e-5)

def test_numerical_stability():
    """Test with extreme logit values"""
    sampler = TemperatureSampler(temperature=1.0, seed=42)

    # Very large logits
    logits = torch.tensor([[1000.0, 999.0, 998.0]])
    probs = sampler.get_probabilities(logits)
    assert not torch.isnan(probs).any()
    assert not torch.isinf(probs).any()

    # Very small logits
    logits = torch.tensor([[-1000.0, -999.0, -998.0]])
    probs = sampler.get_probabilities(logits)
    assert not torch.isnan(probs).any()
    assert not torch.isinf(probs).any()

def test_deterministic_with_seed():
    """Test multiple calls with same seed are identical"""
    logits = torch.randn(8, 200)

    results = []
    for _ in range(3):
        sampler = TemperatureSampler(temperature=0.9, top_k=50, seed=123)
        tokens = sampler.sample(logits)
        results.append(tokens)

    # All results should be identical
    for i in range(1, len(results)):
        assert torch.equal(results[0], results[i])

def test_no_filtering():
    """Test sampler with no filtering applied"""
    sampler = TemperatureSampler(temperature=1.0, seed=42)

    logits = torch.randn(4, 100)
    probs = sampler.get_probabilities(logits)

    # All tokens should have non-zero probability
    assert (probs > 0).all()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
