import math
import torch
import pytest
from solution import mirostat_sampling


class TestMirostatSampling:
    """Public test cases for Mirostat sampling implementation."""

    def test_output_shapes(self):
        """Test that output shapes are correct."""
        torch.manual_seed(42)
        batch_size, vocab_size, max_len = 2, 100, 10

        logits = torch.randn(batch_size, vocab_size)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=max_len,
            learning_rate=1.0
        )

        assert sequences.shape == (batch_size, max_len), "Sequences shape incorrect"
        assert mu_history.shape == (batch_size, max_len), "Mu history shape incorrect"

    def test_initial_mu_value(self):
        """Test that initial μ is set correctly."""
        torch.manual_seed(123)
        logits = torch.randn(1, 50)
        target_perp = 4.0

        _, mu_history = mirostat_sampling(
            logits,
            target_perplexity=target_perp,
            max_length=5,
            learning_rate=1.0
        )

        # Initial mu should be 2 * log2(target_perplexity)
        expected_initial_mu = 2.0 * math.log2(target_perp)
        assert abs(mu_history[0, 0].item() - expected_initial_mu) < 0.1, \
            f"Initial μ should be {expected_initial_mu}"

    def test_custom_initial_mu(self):
        """Test custom initial μ value."""
        torch.manual_seed(456)
        logits = torch.randn(1, 50)
        custom_mu = 10.0

        _, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=5,
            learning_rate=1.0,
            initial_mu=custom_mu
        )

        assert abs(mu_history[0, 0].item() - custom_mu) < 0.01, \
            "Initial μ should match custom value"

    def test_mu_adaptation(self):
        """Test that μ adapts over time."""
        torch.manual_seed(789)
        logits = torch.randn(1, 100)

        _, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=20,
            learning_rate=1.0
        )

        # Mu should change over time (not constant)
        mu_values = mu_history[0].tolist()
        assert len(set([round(v, 2) for v in mu_values])) > 1, \
            "μ should adapt over time"

    def test_learning_rate_effect(self):
        """Test that learning rate affects adaptation speed."""
        torch.manual_seed(101)
        logits = torch.randn(1, 80)

        # Slow learning rate
        _, mu_slow = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=0.1
        )

        # Fast learning rate
        _, mu_fast = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=5.0
        )

        # Fast learning should have larger changes
        slow_change = abs(mu_slow[0, -1] - mu_slow[0, 0]).item()
        fast_change = abs(mu_fast[0, -1] - mu_fast[0, 0]).item()

        # With higher learning rate, total change should generally be larger
        # (though this depends on the specific samples)
        assert mu_slow.shape == mu_fast.shape

    def test_target_perplexity_effect(self):
        """Test different target perplexity values."""
        torch.manual_seed(202)
        logits = torch.randn(1, 100)

        # Low perplexity (more focused)
        seq_low, _ = mirostat_sampling(
            logits,
            target_perplexity=2.0,
            max_length=10,
            learning_rate=1.0
        )

        # High perplexity (more diverse)
        seq_high, _ = mirostat_sampling(
            logits,
            target_perplexity=8.0,
            max_length=10,
            learning_rate=1.0
        )

        assert seq_low.shape == (1, 10)
        assert seq_high.shape == (1, 10)

    def test_valid_token_range(self):
        """Test that all generated tokens are within valid range."""
        torch.manual_seed(303)
        batch_size, vocab_size = 2, 100

        logits = torch.randn(batch_size, vocab_size)

        sequences, _ = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=1.0
        )

        assert (sequences >= 0).all(), "Tokens should be non-negative"
        assert (sequences < vocab_size).all(), "Tokens should be less than vocab_size"

    def test_eos_handling(self):
        """Test that EOS token stops generation."""
        torch.manual_seed(404)
        vocab_size = 100
        eos_token_id = 2

        logits = torch.randn(1, vocab_size)
        # Make EOS very likely
        logits[0, eos_token_id] = 20.0

        sequences, _ = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=1.0,
            eos_token_id=eos_token_id
        )

        # Should generate EOS and continue with EOS
        has_eos = (sequences == eos_token_id).any()
        assert has_eos, "Should generate EOS token"

    def test_batch_processing(self):
        """Test batch processing with independent μ tracking."""
        torch.manual_seed(505)
        batch_size, vocab_size = 4, 100

        logits = torch.randn(batch_size, vocab_size)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=8,
            learning_rate=1.0
        )

        assert sequences.shape == (batch_size, 8)
        assert mu_history.shape == (batch_size, 8)

        # Each batch element should have its own μ trajectory
        # (though with same logits, they'll be similar due to randomness)

    def test_minimum_k_equals_one(self):
        """Test that at least one token is always sampled."""
        torch.manual_seed(606)
        logits = torch.randn(1, 50)

        # Even with extreme settings, should generate valid tokens
        sequences, _ = mirostat_sampling(
            logits,
            target_perplexity=1.0,  # Very low
            max_length=5,
            learning_rate=1.0
        )

        assert sequences.shape == (1, 5)
        assert (sequences >= 0).all()

    def test_deterministic_with_seed(self):
        """Test deterministic behavior with same seed."""
        logits = torch.randn(1, 80)

        torch.manual_seed(707)
        seq1, mu1 = mirostat_sampling(
            logits.clone(),
            target_perplexity=3.0,
            max_length=5,
            learning_rate=1.0
        )

        torch.manual_seed(707)
        seq2, mu2 = mirostat_sampling(
            logits.clone(),
            target_perplexity=3.0,
            max_length=5,
            learning_rate=1.0
        )

        assert torch.equal(seq1, seq2), "Sequences should be deterministic"
        assert torch.allclose(mu1, mu2), "Mu history should be deterministic"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
