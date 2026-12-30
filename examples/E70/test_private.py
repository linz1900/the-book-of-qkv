import torch
import pytest
from solution import speculative_sampling


class TestSpeculativeSamplingPrivate:
    """Private test cases for speculative sampling with comprehensive edge cases."""

    def test_numerical_stability_extreme_logits(self):
        """Test numerical stability with extreme logit values."""
        batch_size, gamma, vocab_size = 1, 5, 100

        # Very large logits
        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size) * 10
        draft_logits[0, 0, 10] = 100.0
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size) * 10
        target_logits[0, 0, 10] = 50.0

        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        assert not torch.isnan(accepted).any(), "Accepted tokens contain NaN"
        assert (accepted >= 0).all(), "Invalid token IDs"

    def test_zero_probability_draft_token(self):
        """Test when draft token has near-zero probability."""
        batch_size, gamma, vocab_size = 1, 3, 50

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        # Make draft token have very low probability in draft model
        token = draft_tokens[0, 0].item()
        draft_logits[0, 0, token] = -50.0

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Should handle gracefully (likely accept due to ratio)
        assert accepted.shape[0] == batch_size
        assert num_accepted[0] >= 0

    def test_adjusted_distribution_correctness(self):
        """Test that adjusted distribution is computed correctly after rejection."""
        torch.manual_seed(606)
        batch_size, gamma, vocab_size = 1, 5, 100

        # Create specific scenario
        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)

        # Make first token certain to be rejected
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))
        first_token = draft_tokens[0, 0].item()

        # High prob in draft, low in target -> certain rejection
        draft_logits[0, 0, first_token] = 10.0
        target_logits[0, 0, first_token] = -10.0

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Should have resampled from adjusted distribution
        assert accepted.shape[1] >= 1
        resampled = accepted[0, 0].item()
        assert 0 <= resampled < vocab_size

    def test_all_tokens_rejected_immediately(self):
        """Test when first token is always rejected."""
        torch.manual_seed(707)
        batch_size, gamma, vocab_size = 2, 5, 80

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        # Make all first tokens unlikely in target
        for b in range(batch_size):
            token = draft_tokens[b, 0].item()
            target_logits[b, 0, token] = -30.0

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Should have resampled tokens
        assert accepted.shape[1] >= 1
        assert (num_accepted == 0).all(), "No tokens should be accepted"

    def test_bonus_token_sampling(self):
        """Test that bonus token is sampled when all tokens accepted."""
        torch.manual_seed(808)
        batch_size, gamma, vocab_size = 1, 3, 100

        # Make distributions very similar to ensure acceptance
        base_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_logits = base_logits + torch.randn_like(base_logits) * 0.01
        target_logits = base_logits + torch.randn_like(base_logits) * 0.01

        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # With very similar distributions, likely all accepted
        if num_accepted[0] == gamma:
            assert accepted.shape[1] == gamma + 1, "Should include bonus token"

    def test_temperature_extremes(self):
        """Test extreme temperature values."""
        batch_size, gamma, vocab_size = 1, 3, 50

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        # Very low temperature
        accepted_low, num_low = speculative_sampling(
            draft_logits, target_logits, draft_tokens.clone(),
            gamma, temperature=0.1
        )

        # Very high temperature
        accepted_high, num_high = speculative_sampling(
            draft_logits, target_logits, draft_tokens.clone(),
            gamma, temperature=2.0
        )

        assert (accepted_low >= 0).all()
        assert (accepted_high >= 0).all()
        assert 0 <= num_low[0] <= gamma
        assert 0 <= num_high[0] <= gamma

    def test_large_batch_consistency(self):
        """Test consistency with larger batch sizes."""
        torch.manual_seed(909)
        batch_size, gamma, vocab_size = 16, 5, 120

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        assert accepted.shape[0] == batch_size
        assert num_accepted.shape == (batch_size,)
        assert (num_accepted >= 0).all()
        assert (num_accepted <= gamma).all()

    def test_acceptance_ratio_boundary(self):
        """Test acceptance ratio computation at boundaries."""
        batch_size, gamma, vocab_size = 1, 3, 50

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        # Make target prob >> draft prob (ratio > 1, should accept)
        token = draft_tokens[0, 0].item()
        draft_logits[0, 0, token] = -5.0
        target_logits[0, 0, token] = 5.0

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # First token should be accepted with high probability
        assert accepted.shape[0] == batch_size

    def test_sequential_verification_order(self):
        """Test that tokens are verified in sequential order."""
        torch.manual_seed(1010)
        batch_size, gamma, vocab_size = 1, 5, 100

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        # Make 3rd token (index 2) certain to reject
        token_2 = draft_tokens[0, 2].item()
        draft_logits[0, 2, token_2] = 10.0
        target_logits[0, 2, token_2] = -10.0

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Should stop at or before position 2
        assert num_accepted[0] <= 2, "Should stop at first rejection"

    def test_identical_batch_elements(self):
        """Test with identical inputs across batch."""
        torch.manual_seed(1111)
        batch_size, gamma, vocab_size = 4, 3, 60

        # Create identical logits
        draft_single = torch.randn(1, gamma + 1, vocab_size)
        target_single = torch.randn(1, gamma + 1, vocab_size)
        tokens_single = torch.randint(0, vocab_size, (1, gamma))

        draft_logits = draft_single.expand(batch_size, -1, -1).clone()
        target_logits = target_single.expand(batch_size, -1, -1).clone()
        draft_tokens = tokens_single.expand(batch_size, -1).clone()

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Due to randomness, results may differ, but all should be valid
        assert (num_accepted >= 0).all()
        assert (num_accepted <= gamma).all()

    def test_vocabulary_size_variations(self):
        """Test with different vocabulary sizes."""
        torch.manual_seed(1212)
        gamma = 3

        for vocab_size in [20, 100, 500]:
            batch_size = 1
            draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
            target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
            draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

            accepted, num_accepted = speculative_sampling(
                draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
            )

            assert (accepted < vocab_size).all(), f"Invalid tokens for vocab_size={vocab_size}"
            assert 0 <= num_accepted[0] <= gamma

    def test_max_gamma_value(self):
        """Test with maximum gamma value."""
        torch.manual_seed(1313)
        batch_size, gamma, vocab_size = 1, 10, 100

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        assert accepted.shape[1] <= gamma + 1
        assert 0 <= num_accepted[0] <= gamma

    def test_output_length_consistency(self):
        """Test that output length is consistent with acceptance count."""
        torch.manual_seed(1414)
        batch_size, gamma, vocab_size = 2, 5, 80

        draft_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        target_logits = torch.randn(batch_size, gamma + 1, vocab_size)
        draft_tokens = torch.randint(0, vocab_size, (batch_size, gamma))

        accepted, num_accepted = speculative_sampling(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )

        # Output should contain num_accepted + 1 token (including resampled/bonus)
        for b in range(batch_size):
            expected_min_len = num_accepted[b].item() + 1
            actual_len = accepted.shape[1]
            assert actual_len >= expected_min_len, \
                f"Batch {b}: Expected at least {expected_min_len} tokens, got {actual_len}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
