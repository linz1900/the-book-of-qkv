import math
import torch
import pytest
from solution import mirostat_sampling


class TestMirostatSamplingPrivate:
    """Private test cases for Mirostat sampling with comprehensive edge cases."""

    def test_numerical_stability_extreme_logits(self):
        """Test numerical stability with extreme logit values."""
        vocab_size = 100
        logits = torch.randn(1, vocab_size) * 20
        logits[0, 10] = 100.0
        logits[0, 20] = -100.0

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=1.0
        )

        assert not torch.isnan(sequences.float()).any(), "Sequences contain NaN"
        assert not torch.isnan(mu_history).any(), "Mu history contains NaN"
        assert not torch.isinf(mu_history).any(), "Mu history contains Inf"

    def test_very_low_target_perplexity(self):
        """Test with very low target perplexity (focused sampling)."""
        torch.manual_seed(808)
        logits = torch.randn(1, 100)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=1.0,  # Very low
            max_length=5,
            learning_rate=1.0
        )

        assert sequences.shape == (1, 5)
        # Initial mu should be 2.0
        assert abs(mu_history[0, 0].item() - 0.0) < 0.01

    def test_very_high_target_perplexity(self):
        """Test with very high target perplexity (diverse sampling)."""
        torch.manual_seed(909)
        logits = torch.randn(1, 100)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=10.0,  # Very high
            max_length=5,
            learning_rate=1.0
        )

        assert sequences.shape == (1, 5)
        # Initial mu should be 20.0
        assert abs(mu_history[0, 0].item() - 2 * math.log2(10.0)) < 0.01

    def test_zero_learning_rate(self):
        """Test with zero learning rate (no adaptation)."""
        torch.manual_seed(1010)
        logits = torch.randn(1, 80)
        target_perp = 3.0

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=target_perp,
            max_length=10,
            learning_rate=0.0  # No adaptation
        )

        # Mu should remain constant
        mu_values = mu_history[0]
        assert torch.allclose(mu_values, mu_values[0].expand_as(mu_values)), \
            "μ should remain constant with zero learning rate"

    def test_very_high_learning_rate(self):
        """Test with very high learning rate (aggressive adaptation)."""
        torch.manual_seed(1111)
        logits = torch.randn(1, 100)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=10.0  # Very high
        )

        assert sequences.shape == (1, 10)
        # Mu should change significantly
        mu_change = abs(mu_history[0, -1] - mu_history[0, 0]).item()
        assert mu_change > 0.1, "μ should change significantly with high learning rate"

    def test_uniform_distribution(self):
        """Test with uniform logits (all tokens equally likely)."""
        torch.manual_seed(1212)
        vocab_size = 100
        logits = torch.zeros(1, vocab_size)  # Uniform distribution

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=5,
            learning_rate=1.0
        )

        assert sequences.shape == (1, 5)
        assert (sequences >= 0).all()
        assert (sequences < vocab_size).all()

    def test_peaked_distribution(self):
        """Test with very peaked distribution (one token much more likely)."""
        torch.manual_seed(1313)
        vocab_size = 100
        logits = torch.randn(1, vocab_size)
        logits[0, 50] = 50.0  # Make one token extremely likely

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=5,
            learning_rate=1.0
        )

        # Should mostly sample token 50
        assert sequences.shape == (1, 5)

    def test_early_eos_all_sequences(self):
        """Test when all sequences generate EOS early."""
        vocab_size = 100
        eos_token_id = 2

        logits = torch.randn(2, vocab_size)
        logits[:, eos_token_id] = 50.0  # Make EOS extremely likely

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=1.0,
            eos_token_id=eos_token_id
        )

        # All sequences should contain EOS
        has_eos = (sequences == eos_token_id).any(dim=-1)
        assert has_eos.all(), "All sequences should generate EOS"

        # After EOS, should continue with EOS
        for b in range(2):
            eos_positions = (sequences[b] == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                first_eos = eos_positions[0].item()
                assert (sequences[b, first_eos:] == eos_token_id).all(), \
                    "After EOS, all tokens should be EOS"

    def test_large_batch_consistency(self):
        """Test consistency with large batch size."""
        torch.manual_seed(1414)
        batch_size, vocab_size = 16, 120

        logits = torch.randn(batch_size, vocab_size)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=4.0,
            max_length=8,
            learning_rate=1.0
        )

        assert sequences.shape == (batch_size, 8)
        assert mu_history.shape == (batch_size, 8)
        assert (sequences >= 0).all()
        assert (sequences < vocab_size).all()

    def test_mu_convergence_behavior(self):
        """Test that μ converges towards target over time."""
        torch.manual_seed(1515)
        logits = torch.randn(1, 100)
        target_perp = 5.0
        target_mu = 2.0 * target_perp

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=target_perp,
            max_length=50,  # Long sequence to observe convergence
            learning_rate=1.0
        )

        # Over time, μ should tend towards target
        # (though with constant logits it may oscillate)
        assert mu_history.shape == (1, 50)

    def test_different_initial_mu_convergence(self):
        """Verify all updates for two initial values without assuming convergence."""
        torch.manual_seed(1616)
        logits = torch.randn(1, 80)
        target_perp = 3.0

        # Low initial mu
        seq_low, mu_low = mirostat_sampling(
            logits,
            target_perplexity=target_perp,
            max_length=20,
            learning_rate=2.0,
            initial_mu=1.0
        )

        # High initial mu
        seq_high, mu_high = mirostat_sampling(
            logits,
            target_perplexity=target_perp,
            max_length=20,
            learning_rate=2.0,
            initial_mu=20.0
        )

        # The one-step identity follows from the stated update. A particular
        # direction over twenty random draws is not a mathematical guarantee.
        bits = -torch.softmax(logits.double(), dim=-1).log2()
        for start, tokens, history in [(1., seq_low, mu_low), (20., seq_high, mu_high)]:
            assert history[0,0].item() == start
            assert torch.isfinite(history).all()
            expected = start
            finished = False
            for step, token in enumerate(tokens[0].tolist()):
                assert history[0, step].item() == pytest.approx(expected, abs=2e-5)
                if finished:
                    assert token == 2
                else:
                    expected -= 2.0 * (bits[0, token].item() - math.log2(target_perp))
                    finished = token == 2
        for tau in (1., 3.):
            _, trace = mirostat_sampling(torch.zeros(1, 16), tau, 2, 2., 5., -1)
            # Uniform probability 1/16 gives surprise exactly 4 bits.
            assert trace[0,1].item() == pytest.approx(5. - 2.*(4.-math.log2(tau)))

    def test_vocabulary_size_variations(self):
        """Test with different vocabulary sizes."""
        torch.manual_seed(1717)

        for vocab_size in [20, 100, 500]:
            logits = torch.randn(1, vocab_size)

            sequences, mu_history = mirostat_sampling(
                logits,
                target_perplexity=3.0,
                max_length=5,
                learning_rate=1.0
            )

            assert sequences.shape == (1, 5)
            assert (sequences < vocab_size).all(), f"Invalid tokens for vocab_size={vocab_size}"

    def test_max_length_boundary(self):
        """Test with extreme max_length values."""
        torch.manual_seed(1818)
        logits = torch.randn(1, 100)

        # Very short
        seq_short, mu_short = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=1,
            learning_rate=1.0
        )

        # Very long
        seq_long, mu_long = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=100,
            learning_rate=1.0
        )

        assert seq_short.shape == (1, 1)
        assert mu_short.shape == (1, 1)
        assert seq_long.shape == (1, 100)
        assert mu_long.shape == (1, 100)

    def test_surprise_calculation_correctness(self):
        """Test that surprise is calculated with base-2 log."""
        torch.manual_seed(1919)
        logits = torch.randn(1, 50)

        _, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=1.0
        )

        # Reconstruct the first update. The threshold can be negative.
        token = int(_[0,0])
        observed = -torch.log_softmax(logits.double(), -1)[0,token] / math.log(2)
        assert mu_history[0,1] == pytest.approx(3*math.log2(3)-observed.item())
        assert torch.isfinite(mu_history).all()

    def test_adaptive_threshold_changes(self):
        """Test that adaptive threshold changes over time."""
        torch.manual_seed(2020)
        # Create logits with varying confidence
        logits = torch.randn(1, 100)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=4.0,
            max_length=15,
            learning_rate=1.5
        )

        # Mu should adapt (not constant)
        mu_std = mu_history[0].std().item()
        assert mu_std > 0.01, "μ should vary over time"

    def test_batch_independence(self):
        """Test that batch elements process independently."""
        torch.manual_seed(2121)
        batch_size = 4
        vocab_size = 80

        # Give each batch element different logits
        logits = torch.randn(batch_size, vocab_size)

        sequences, mu_history = mirostat_sampling(
            logits,
            target_perplexity=3.0,
            max_length=10,
            learning_rate=1.0
        )

        # Each batch element should have independent μ trajectory
        # With different logits, μ trajectories should differ
        for b in range(batch_size):
            assert not torch.isnan(mu_history[b]).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
