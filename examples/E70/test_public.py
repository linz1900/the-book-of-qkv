import torch
import pytest
from solution import speculative_sampling


class TestSpeculativeSampling:
    """Public test cases for speculative sampling implementation."""

    def test_output_shapes(self):
        """Test that output shapes are correct."""
        torch.manual_seed(42)
        batch_size, gamma, vocab_size = 2, 5, 100

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        assert accepted.shape[0] == batch_size, "Batch size incorrect"
        assert accepted.shape[1] <= gamma + 1, "Too many tokens accepted"
        assert num_accepted.shape == (batch_size,), "num_accepted shape incorrect"

    def test_perfect_agreement_accepts_all(self):
        """Test that identical distributions accept all tokens."""
        torch.manual_seed(123)
        batch_size, gamma, vocab_size = 1, 5, 50

        # Identical logits
        logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits=logits,
            target_logits=logits,
            draft_tokens=draft_tokens,
            gamma=gamma,
            temperature=1.0
        )

        # Should accept all gamma tokens
        assert num_accepted[0] == gamma, "Should accept all tokens with identical distributions"
        # Plus one bonus token
        assert accepted.shape[1] == gamma + 1, "Should include bonus token"

    def test_divergent_distributions(self):
        """Test that divergent distributions lead to rejections."""
        torch.manual_seed(456)
        batch_size, gamma, vocab_size = 1, 5, 100

        # Very different distributions
        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size) * 2

        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # With random divergent distributions, likely some rejections
        assert accepted.shape[0] == batch_size
        assert num_accepted[0] <= gamma

    def test_temperature_effect(self):
        """Test that temperature affects sampling behavior."""
        torch.manual_seed(789)
        batch_size, gamma, vocab_size = 1, 5, 80

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        # Low temperature (more peaked)
        _, num_low = speculative_sampling(
            draft_logits, target_logits, draft_tokens.clone(),
            gamma, temperature=0.5
        )

        # High temperature (more uniform)
        _, num_high = speculative_sampling(
            draft_logits, target_logits, draft_tokens.clone(),
            gamma, temperature=1.5
        )

        # Both should be valid
        assert 0 <= num_low[0] <= gamma
        assert 0 <= num_high[0] <= gamma

    def test_batch_independence(self):
        """Test that batch elements are processed independently."""
        torch.manual_seed(101)
        batch_size, gamma, vocab_size = 4, 3, 60

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Each batch element should have valid acceptance count
        assert num_accepted.shape == (batch_size,)
        assert (num_accepted >= 0).all()
        assert (num_accepted <= gamma).all()

    def test_early_stopping(self):
        """Test that verification stops at first rejection."""
        torch.manual_seed(202)
        batch_size, gamma, vocab_size = 1, 5, 100

        # Create scenario where first token likely rejected
        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)

        # Make first draft token very unlikely in target
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))
        first_token = draft_tokens[0, 0].item()

        # Strongly suppress first token in target
        target_logits[0, 0, first_token] = -20.0

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Should have resampled a different token
        assert accepted.shape[1] >= 1, "Should have at least resampled token"

    def test_valid_token_range(self):
        """Test that all generated tokens are within valid range."""
        torch.manual_seed(303)
        batch_size, gamma, vocab_size = 2, 4, 50

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # All tokens should be in valid range
        assert (accepted >= 0).all(), "Tokens should be non-negative"
        assert (accepted < vocab_size).all(), "Tokens should be less than vocab_size"

    def test_single_token_speculation(self):
        """Test with gamma=1 (single speculative token)."""
        torch.manual_seed(404)
        batch_size, gamma, vocab_size = 1, 1, 100

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Should accept 0 or 1 token, plus possibly bonus/resampled
        assert num_accepted[0] in [0, 1]
        assert accepted.shape[1] >= 1

    def test_large_gamma(self):
        """Test with larger gamma value."""
        torch.manual_seed(505)
        batch_size, gamma, vocab_size = 1, 10, 100

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        assert 0 <= num_accepted[0] <= gamma
        assert accepted.shape[1] <= gamma + 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
