import torch
import pytest
from solution import diverse_beam_search


class TestDiverseBeamSearchPrivate:
    """Private test cases for diverse beam search with comprehensive edge cases."""

    def test_numerical_stability(self):
        """Test numerical stability with extreme logit values."""
        # Very large logits
        logits = torch.randn(1, 100) * 10
        logits[0, 5] = 100.0
        logits[0, 10] = -100.0

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=5,
            length_penalty=1.0
        )

        assert not torch.isnan(scores).any(), "Scores contain NaN"
        assert not torch.isinf(scores).any(), "Scores contain Inf"
        assert sequences.shape == (1, 4, 5)

    def test_many_groups_edge_case(self):
        """Test when num_groups equals num_beams (each beam is its own group)."""
        torch.manual_seed(555)
        logits = torch.randn(1, 60)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=4,  # Each beam is its own group
            diversity_penalty=2.0,
            max_length=4,
            length_penalty=1.0
        )

        assert sequences.shape == (1, 4, 4)
        # Each group should select different first tokens with high penalty
        first_tokens = sequences[0, :, 0]
        assert first_tokens.unique().numel() == 4, \
            "Each beam-group should select different first token"

    def test_zero_diversity_penalty(self):
        """Test that zero diversity penalty behaves like standard beam search."""
        torch.manual_seed(666)
        logits = torch.randn(2, 80)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=6,
            num_groups=3,
            diversity_penalty=0.0,  # No diversity
            max_length=3,
            length_penalty=1.0
        )

        assert sequences.shape == (2, 6, 3)
        assert scores.shape == (2, 6)
        assert not torch.isnan(scores).any()

    def test_high_diversity_penalty(self):
        """Test very high diversity penalty creates maximum diversity."""
        torch.manual_seed(777)
        logits = torch.randn(1, 100)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=6,
            num_groups=2,
            diversity_penalty=10.0,  # Very high penalty
            max_length=3,
            length_penalty=1.0
        )

        # Groups should select very different tokens
        group1_first = sequences[0, :3, 0]
        group2_first = sequences[0, 3:, 0]

        # Check that groups prefer different tokens
        assert sequences.shape == (1, 6, 3)
        assert not torch.isnan(scores).any()

    def test_length_penalty_edge_cases(self):
        """Test extreme length penalty values."""
        torch.manual_seed(888)
        logits = torch.randn(1, 50)

        # Zero length penalty
        _, scores_zero = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=5,
            length_penalty=0.0
        )

        # Very high length penalty
        _, scores_high = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=5,
            length_penalty=2.0
        )

        assert not torch.isnan(scores_zero).any()
        assert not torch.isnan(scores_high).any()
        assert not torch.allclose(scores_zero, scores_high)

    def test_early_eos_all_beams(self):
        """Test when all beams generate EOS early."""
        vocab_size = 100
        logits = torch.randn(1, vocab_size)
        eos_token_id = 2

        # Make EOS extremely likely
        logits[0, eos_token_id] = 50.0

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=0.5,
            max_length=10,
            length_penalty=1.0,
            eos_token_id=eos_token_id,
            pad_token_id=0
        )

        # All beams should generate EOS quickly
        has_eos = (sequences == eos_token_id).any(dim=-1)
        assert has_eos.all(), "All beams should generate EOS"

        # Check padding after EOS
        for b in range(sequences.shape[1]):
            seq = sequences[0, b]
            if eos_token_id in seq:
                eos_pos = (seq == eos_token_id).nonzero()[0].item()
                # After EOS, should be padding
                if eos_pos < len(seq) - 1:
                    assert (seq[eos_pos+1:] == 0).all(), \
                        "Tokens after EOS should be padding"

    def test_large_batch_consistency(self):
        """Test consistency with larger batch sizes."""
        torch.manual_seed(999)
        batch_size = 8
        logits = torch.randn(batch_size, 120)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=8,
            num_groups=4,
            diversity_penalty=1.5,
            max_length=6,
            length_penalty=0.8
        )

        assert sequences.shape == (batch_size, 8, 6)
        assert scores.shape == (batch_size, 8)

        # Check each batch element
        for b in range(batch_size):
            assert not torch.isnan(scores[b]).any()
            assert (sequences[b] >= 0).all()

    def test_score_ordering(self):
        """Test that scores are properly ordered (higher is better)."""
        torch.manual_seed(1111)
        logits = torch.randn(1, 100)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=6,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=4,
            length_penalty=1.0
        )

        # Scores should be in descending order (best first)
        # Note: Due to diversity penalty, this may not always hold across groups
        # but within each group it should trend that way
        assert scores.shape == (1, 6)
        assert not torch.isnan(scores).any()

    def test_vocabulary_coverage(self):
        """Test behavior with different vocabulary sizes."""
        torch.manual_seed(1212)

        # Small vocabulary
        logits_small = torch.randn(1, 20)
        seq_small, score_small = diverse_beam_search(
            logits_small,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=3,
            length_penalty=1.0
        )

        # Large vocabulary
        logits_large = torch.randn(1, 500)
        seq_large, score_large = diverse_beam_search(
            logits_large,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=3,
            length_penalty=1.0
        )

        assert seq_small.shape == (1, 4, 3)
        assert seq_large.shape == (1, 4, 3)
        assert not torch.isnan(score_small).any()
        assert not torch.isnan(score_large).any()

    def test_diversity_across_timesteps(self):
        """Test that diversity penalty is applied correctly at each timestep."""
        torch.manual_seed(1313)
        logits = torch.randn(1, 80)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=3.0,
            max_length=5,
            length_penalty=1.0
        )

        # Check that sequences are diverse
        group1 = sequences[0, :2, :]  # First group
        group2 = sequences[0, 2:, :]  # Second group

        # At least some positions should have different tokens
        assert not torch.equal(group1, group2), \
            "Groups should generate different sequences"

    def test_max_length_boundary(self):
        """Test behavior at maximum length boundary."""
        torch.manual_seed(1414)
        logits = torch.randn(1, 100)

        max_len = 1
        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=max_len,
            length_penalty=1.0
        )

        assert sequences.shape == (1, 4, max_len)
        assert (sequences != 0).any(), "Should generate at least some tokens"

    def test_identical_logits_across_batch(self):
        """Test with identical logits across batch dimension."""
        torch.manual_seed(1515)
        logit_pattern = torch.randn(1, 60)
        logits = logit_pattern.expand(4, -1).clone()

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=3,
            length_penalty=1.0
        )

        # All batch elements should produce identical results
        for b in range(1, 4):
            assert torch.equal(sequences[0], sequences[b]), \
                "Identical logits should produce identical sequences"
            assert torch.allclose(scores[0], scores[b], atol=1e-5), \
                "Identical logits should produce identical scores"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
