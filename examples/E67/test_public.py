import torch
import pytest
from solution import diverse_beam_search


class TestDiverseBeamSearch:
    """Public test cases for diverse beam search implementation."""

    def test_output_shapes(self):
        """Test that output shapes are correct."""
        torch.manual_seed(42)
        logits = torch.randn(2, 100)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=5,
            length_penalty=1.0
        )

        assert sequences.shape == (2, 4, 5), "Sequences shape incorrect"
        assert scores.shape == (2, 4), "Scores shape incorrect"

    def test_single_group_equals_standard_beam(self):
        """Test that single group (num_groups=1) behaves like standard beam search."""
        torch.manual_seed(123)
        logits = torch.randn(1, 50)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=1,
            diversity_penalty=1.0,  # Should have no effect with 1 group
            max_length=3,
            length_penalty=1.0
        )

        # All sequences should be valid
        assert sequences.shape == (1, 4, 3)
        assert not torch.isnan(scores).any()
        assert not torch.isinf(scores).any()

    def test_diversity_penalty_effect(self):
        """Check soft penalties against explicit scores, with and without a crossover."""
        torch.manual_seed(456)
        # Create biased logits where one token is much more likely
        logits = torch.randn(1, 100)
        logits[0, 10] = 10.0  # Make token 10 very likely

        # No diversity penalty
        seq_no_penalty, _ = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=0.0,
            max_length=3,
            length_penalty=1.0
        )

        # High diversity penalty
        seq_with_penalty, _ = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=5.0,
            max_length=3,
            length_penalty=1.0
        )

        # The previous assertion assumed the number of distinct first
        # tokens in final paths increases monotonically. The winner can
        # survive a penalty of 5 since 10 - 5 is still above every rival.
        assert logits[0].topk(2).values.diff().abs().item() > 5.
        assert seq_with_penalty[0, :, 0].eq(10).all()
        # A strong preference still changes a runner-up. Check the first
        # expansion before later iterations can prune any initial path.
        initial, _ = diverse_beam_search(logits, 4, 2, 5., 1)
        legal = logits[0].clone()
        legal[0] = -torch.inf   # reserved padding
        first = legal.topk(2).indices
        legal[first] -= 5.
        second = legal.topk(2).indices
        assert torch.equal(initial[0, :2, 0], first)
        assert torch.equal(initial[0, 2:, 0], second)
        assert not torch.equal(first, second)
        # The zero-penalty control must agree with an ordinary beam.
        plain, _ = diverse_beam_search(logits, 4, 1, 0., 3)
        assert torch.equal(seq_no_penalty, plain)

    def test_length_normalization(self):
        """Test that length penalty affects final scores."""
        torch.manual_seed(789)
        logits = torch.randn(1, 50)

        # No length penalty
        _, scores_no_penalty = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=0.5,
            max_length=5,
            length_penalty=0.0
        )

        # Strong length penalty
        _, scores_with_penalty = diverse_beam_search(
            logits,
            num_beams=4,
            num_groups=2,
            diversity_penalty=0.5,
            max_length=5,
            length_penalty=1.0
        )

        # Scores should differ
        assert not torch.allclose(scores_no_penalty, scores_with_penalty), \
            "Length penalty should affect scores"

    def test_eos_handling(self):
        """Test that EOS token properly terminates sequences."""
        torch.manual_seed(101)
        vocab_size = 100
        logits = torch.randn(1, vocab_size)

        # Make EOS very likely
        eos_token_id = 2
        logits[0, eos_token_id] = 15.0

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

        # Check that sequences contain EOS
        has_eos = (sequences == eos_token_id).any(dim=-1)
        assert has_eos.any(), "Some beams should generate EOS"

    def test_batch_processing(self):
        """Test that batch processing works correctly."""
        torch.manual_seed(202)
        batch_size = 3
        logits = torch.randn(batch_size, 80)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=6,
            num_groups=3,
            diversity_penalty=1.0,
            max_length=4,
            length_penalty=0.6
        )

        assert sequences.shape == (batch_size, 6, 4)
        assert scores.shape == (batch_size, 6)

        # Each batch element should have different sequences
        for b in range(batch_size):
            assert not torch.isnan(scores[b]).any()

    def test_group_partitioning(self):
        """Test correct partitioning of beams into groups."""
        torch.manual_seed(303)
        logits = torch.randn(1, 50)

        sequences, scores = diverse_beam_search(
            logits,
            num_beams=9,
            num_groups=3,
            diversity_penalty=1.5,
            max_length=3,
            length_penalty=1.0
        )

        assert sequences.shape == (1, 9, 3)
        assert scores.shape == (1, 9)

        # All beams should have generated valid sequences
        assert (sequences != 0).any(dim=-1).all(), "All beams should generate tokens"

    def test_deterministic_output(self):
        """Test that same seed produces same output."""
        logits = torch.randn(1, 100)

        torch.manual_seed(404)
        seq1, score1 = diverse_beam_search(
            logits.clone(),
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=5,
            length_penalty=1.0
        )

        torch.manual_seed(404)
        seq2, score2 = diverse_beam_search(
            logits.clone(),
            num_beams=4,
            num_groups=2,
            diversity_penalty=1.0,
            max_length=5,
            length_penalty=1.0
        )

        assert torch.equal(seq1, seq2), "Sequences should be deterministic"
        assert torch.allclose(score1, score2), "Scores should be deterministic"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
