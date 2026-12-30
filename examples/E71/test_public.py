import torch
import pytest
from solution import classifier_free_guidance_sampling


class TestClassifierFreeGuidanceSampling:
    """Public test cases for classifier-free guidance sampling."""

    def test_output_shape(self):
        """Test that output shape is correct."""
        torch.manual_seed(42)
        batch_size, vocab_size, max_length = 2, 100, 10

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.0,
            max_length=max_length,
            temperature=1.0
        )

        assert sequences.shape == (batch_size, max_length), "Output shape incorrect"

    def test_guidance_scale_zero_uses_unconditional(self):
        """Test that guidance_scale=0 uses only unconditional logits."""
        torch.manual_seed(123)
        batch_size, vocab_size = 1, 50

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Make unconditional strongly prefer token 10
        uncond_logits[0, 10] = 20.0

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=0.0,  # Pure unconditional
            max_length=5,
            temperature=1.0
        )

        # Should generate based on unconditional distribution
        assert sequences.shape == (1, 5)

    def test_guidance_scale_one_uses_conditional(self):
        """Test that guidance_scale=1 uses only conditional logits."""
        torch.manual_seed(456)
        batch_size, vocab_size = 1, 50

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Make conditional strongly prefer token 20
        cond_logits[0, 20] = 20.0

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.0,  # Standard conditional
            max_length=5,
            temperature=1.0
        )

        # Should generate based on conditional distribution
        assert sequences.shape == (1, 5)

    def test_high_guidance_scale(self):
        """Test behavior with high guidance scale."""
        torch.manual_seed(789)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=7.5,  # High guidance
            max_length=8,
            temperature=1.0
        )

        assert sequences.shape == (1, 8)
        assert (sequences >= 0).all(), "Invalid token IDs"

    def test_temperature_effect(self):
        """Test that temperature affects sampling."""
        torch.manual_seed(101)
        batch_size, vocab_size = 1, 80

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Low temperature (more peaked)
        seq_low = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=0.5
        )

        # High temperature (more uniform)
        seq_high = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=5,
            temperature=1.5
        )

        assert seq_low.shape == (1, 5)
        assert seq_high.shape == (1, 5)

    def test_top_k_filtering(self):
        """Test top-k filtering."""
        torch.manual_seed(202)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.5,
            max_length=10,
            temperature=1.0,
            top_k=20  # Only sample from top 20 tokens
        )

        assert sequences.shape == (1, 10)
        assert (sequences >= 0).all()

    def test_top_p_filtering(self):
        """Test top-p (nucleus) filtering."""
        torch.manual_seed(303)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.0,
            max_length=10,
            temperature=1.0,
            top_p=0.9  # Nucleus sampling
        )

        assert sequences.shape == (1, 10)
        assert (sequences >= 0).all()

    def test_combined_top_k_top_p(self):
        """Test combining top-k and top-p filtering."""
        torch.manual_seed(404)
        batch_size, vocab_size = 1, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=3.0,
            max_length=8,
            temperature=1.0,
            top_k=50,
            top_p=0.95
        )

        assert sequences.shape == (1, 8)

    def test_eos_handling(self):
        """Test that EOS token stops generation."""
        torch.manual_seed(505)
        batch_size, vocab_size = 1, 100
        eos_token_id = 2

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        # Make EOS very likely
        cond_logits[0, eos_token_id] = 20.0
        uncond_logits[0, eos_token_id] = 20.0

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=1.0,
            max_length=10,
            temperature=1.0,
            eos_token_id=eos_token_id
        )

        # Should generate EOS and then continue with EOS
        has_eos = (sequences == eos_token_id).any()
        assert has_eos, "Should generate EOS token"

    def test_batch_processing(self):
        """Test batch processing."""
        torch.manual_seed(606)
        batch_size, vocab_size = 4, 100

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        sequences = classifier_free_guidance_sampling(
            cond_logits, uncond_logits,
            guidance_scale=2.5,
            max_length=6,
            temperature=1.0
        )

        assert sequences.shape == (batch_size, 6)
        assert (sequences >= 0).all()

    def test_deterministic_with_seed(self):
        """Test that same seed produces same output."""
        batch_size, vocab_size = 1, 80

        cond_logits = torch.randn(batch_size, vocab_size)
        uncond_logits = torch.randn(batch_size, vocab_size)

        torch.manual_seed(707)
        seq1 = classifier_free_guidance_sampling(
            cond_logits.clone(), uncond_logits.clone(),
            guidance_scale=1.5,
            max_length=5,
            temperature=1.0
        )

        torch.manual_seed(707)
        seq2 = classifier_free_guidance_sampling(
            cond_logits.clone(), uncond_logits.clone(),
            guidance_scale=1.5,
            max_length=5,
            temperature=1.0
        )

        assert torch.equal(seq1, seq2), "Results should be deterministic with same seed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
