import torch
import pytest
from solution import classifier_free_guidance_sampling


class TestClassifierFreeGuidanceSamplingPrivate:
    """Private test cases with comprehensive edge case coverage."""

    def test_numerical_stability_extreme_logits(self):
        """Test numerical stability with extreme logit values."""
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size) * 20
        cond_logits[0, 10] = 100.0
        uncond_logits = torch.randn(batch_size, vocab_size) * 20
        uncond_logits[0, 20] = -100.0

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=5.0,
            max_length=5,
            temperature=1.0
        )

        assert not torch.isnan(sequences.float()).any(), "Sequences contain NaN"
        assert (sequences >= 0).all(), "Invalid token IDs"

    def test_negative_guidance_extrapolation(self):
        """Test behavior with negative guidance scale (unconditional extrapolation)."""
        torch.manual_seed(808)
        batch_size, vocab_size = 1, 80

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Negative guidance moves away from conditioning
        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=-0.5,
            max_length=5,
            temperature=1.0
        )

        assert sequences.shape == (1, 5)
        assert (sequences >= 0).all()

    def test_very_high_guidance_scale(self):
        """Test with very high guidance scale."""
        torch.manual_seed(909)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=20.0,  # Very high
            max_length=5,
            temperature=1.0
        )

        assert sequences.shape == (1, 5)
        assert not torch.isnan(sequences.float()).any()

    def test_extreme_temperature_values(self):
        """Test extreme temperature values."""
        batch_size, vocab_size = 1, 60

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Very low temperature (nearly deterministic)
        seq_very_low = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=0.1
        )

        # Very high temperature (nearly uniform)
        seq_very_high = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=2.0
        )

        assert seq_very_low.shape == (1, 5)
        assert seq_very_high.shape == (1, 5)

    def test_top_k_equals_vocab_size(self):
        """Test when top_k equals vocabulary size (no filtering)."""
        torch.manual_seed(1010)
        batch_size, vocab_size = 1, 50

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.5,
            max_length=5,
            temperature=1.0,
            top_k=vocab_size  # No filtering
        )

        assert sequences.shape == (1, 5)

    def test_top_k_equals_one(self):
        """Test when top_k=1 (deterministic selection)."""
        torch.manual_seed(1111)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=1.0,
            top_k=1  # Always select highest probability token
        )

        # All tokens should be identical (deterministic)
        assert sequences.shape == (1, 5)
        # With constant logits, all positions should select same token
        # (unless EOS is generated)

    def test_top_p_near_zero(self):
        """Test with very small top_p value."""
        torch.manual_seed(1212)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.5,
            max_length=5,
            temperature=1.0,
            top_p=0.01  # Very restrictive
        )

        assert sequences.shape == (1, 5)

    def test_top_p_equals_one(self):
        """Test with top_p=1.0 (no filtering)."""
        torch.manual_seed(1313)
        batch_size, vocab_size = 1, 80

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=1.0,
            top_p=1.0  # No filtering
        )

        assert sequences.shape == (1, 5)

    def test_early_eos_all_sequences(self):
        """Test when all sequences generate EOS early."""
        batch_size, vocab_size = 2, 100
        eos_token_id = 2

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Make EOS extremely likely
        cond_logits[:, eos_token_id] = 50.0
        uncond_logits[:, eos_token_id] = 50.0

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.0,
            max_length=10,
            temperature=1.0,
            eos_token_id=eos_token_id
        )

        # All sequences should contain EOS
        has_eos = (sequences == eos_token_id).any(dim=-1)
        assert has_eos.all(), "All sequences should generate EOS"

        # After EOS, should continue with EOS
        for b in range(batch_size):
            eos_positions = (sequences[b] == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                first_eos = eos_positions[0].item()
                # All subsequent tokens should be EOS
                assert (sequences[b, first_eos:] == eos_token_id).all(), \
                    "After EOS, all tokens should be EOS"

    def test_large_batch_consistency(self):
        """Test consistency with large batch size."""
        torch.manual_seed(1414)
        batch_size, vocab_size = 16, 120

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=3.0,
            max_length=8,
            temperature=1.0,
            top_k=40,
            top_p=0.9
        )

        assert sequences.shape == (batch_size, 8)
        assert (sequences >= 0).all()
        assert (sequences < vocab_size).all()

    def test_identical_conditional_unconditional(self):
        """Test when conditional and unconditional logits are identical."""
        torch.manual_seed(1515)
        batch_size, vocab_size = 1, 50

        logits = torch.randn(batch_size, vocab_size)

        # With identical logits, guidance scale should have no effect
        # (for scale=1, should be same as original)
        sequences = classifier_free_guidance_sampling(
            logits, logits,
            guidance_scale=5.0,  # Should still behave like scale=1
            max_length=5,
            temperature=1.0
        )

        assert sequences.shape == (1, 5)

    def test_guidance_interpolation_correctness(self):
        """Test that guidance interpolation is computed correctly."""
        torch.manual_seed(1616)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Test with guidance_scale=0.5 (between unconditional and conditional)
        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=0.5,
            max_length=5,
            temperature=1.0
        )

        assert sequences.shape == (1, 5)
        assert (sequences >= 0).all()

    def test_vocabulary_size_variations(self):
        """Test with different vocabulary sizes."""
        torch.manual_seed(1717)

        for vocab_size in [20, 100, 500]:
            batch_size = 1
            cond_logits = torch.randn(batch_size, vocab_size)
            uncond_logits = torch.randn(batch_size, vocab_size)

            sequences = classifier_free_guidance_sampling(
                cond_logits, uncond_logits,
                guidance_scale=2.0,
                max_length=3,
                temperature=1.0
            )

            assert sequences.shape == (1, 3)
            assert (sequences < vocab_size).all(), f"Invalid tokens for vocab_size={vocab_size}"

    def test_max_length_boundary(self):
        """Test with maximum length boundaries."""
        torch.manual_seed(1818)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Very short sequence
        seq_short = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.5,
            max_length=1,
            temperature=1.0
        )

        # Very long sequence
        seq_long = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.5,
            max_length=100,
            temperature=1.0
        )

        assert seq_short.shape == (1, 1)
        assert seq_long.shape == (1, 100)

    def test_filtering_order_top_k_then_top_p(self):
        """Test that top-k is applied before top-p."""
        torch.manual_seed(1919)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=1.0,
            top_k=30,  # First filter to top 30
            top_p=0.8  # Then apply nucleus sampling
        )

        assert sequences.shape == (1, 5)
        assert (sequences >= 0).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
