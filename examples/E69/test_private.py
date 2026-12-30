import torch
import pytest
from solution import token_healing


class TestTokenHealingPrivate:
    """Private test cases for token healing with comprehensive edge cases."""

    def test_numerical_stability_extreme_logits(self):
        """Test numerical stability with extreme logit values."""
        vocab = {i: f"t{i}" for i in range(50)}
        vocab[10] = " test"
        vocab[11] = " testing"

        prompt = torch.tensor([[5, 10]])
        logits = torch.randn(1, 50) * 20
        logits[0, 11] = 100.0

        output = token_healing(prompt, logits, vocab, max_new_tokens=3, temperature=1.0)

        assert not torch.isnan(output.float()).any(), "Output contains NaN"
        assert output.shape == (1, 5)

    def test_all_valid_tokens_negative_inf_logits(self):
        """Test when all valid healing tokens have -inf logits."""
        vocab = {
            0: " pre",
            1: " prefix",
            2: " prepare"
        }

        prompt = torch.tensor([[0]])
        logits = torch.full((1, 10), float('-inf'))

        output = token_healing(
            torch.tensor([[1, 0]]), logits, vocab,
            max_new_tokens=2, temperature=1.0
        )

        # Should keep original token when all valid tokens have -inf
        assert output[0, 1].item() == 0

    def test_token_not_in_vocab(self):
        """Test when prompt token is not in vocabulary."""
        vocab = {
            0: " hello",
            1: " world"
        }

        # Token 999 not in vocab
        prompt = torch.tensor([[0, 999]])
        logits = torch.randn(1, 10)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        # Should keep token 999 unchanged
        assert output[0, 1].item() == 999

    def test_minimum_prompt_length(self):
        """Test with minimum valid prompt length (2 tokens)."""
        torch.manual_seed(505)
        vocab = {
            0: " a",
            1: " ab",
            2: " abc"
        }

        prompt = torch.tensor([[0, 0]])  # Minimum length
        logits = torch.randn(1, 5)

        output = token_healing(prompt, logits, vocab, max_new_tokens=3, temperature=1.0)

        assert output.shape == (1, 5)

    def test_very_long_prompt(self):
        """Test with long prompt sequence."""
        torch.manual_seed(606)
        vocab = {i: f"word{i}" for i in range(100)}
        vocab[50] = " com"
        vocab[51] = " complete"

        prompt = torch.randint(0, 40, (1, 50))
        prompt[0, -1] = 50

        logits = torch.randn(1, 100)

        output = token_healing(prompt, logits, vocab, max_new_tokens=5, temperature=1.0)

        assert output.shape == (1, 55)

    def test_single_character_prefix(self):
        """Test healing with single character prefix."""
        torch.manual_seed(707)
        vocab = {
            0: "a",
            1: "ab",
            2: "abc",
            3: "ax",
            10: "b"
        }

        prompt = torch.tensor([[10, 0]])
        logits = torch.randn(1, 15)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        healed = output[0, 1].item()
        assert healed in [0, 1, 2, 3], "Should heal to 'a' prefix token"

    def test_unicode_characters(self):
        """Test tokens with unicode characters."""
        vocab = {
            0: " café",
            1: " cafeteria",
            2: " 你好",
            3: " 你好世界"
        }

        prompt = torch.tensor([[2]])
        logits = torch.randn(1, 10)
        logits[0, 3] = 5.0

        output = token_healing(
            torch.tensor([[0, 2]]), logits, vocab,
            max_new_tokens=2, temperature=1.0
        )

        assert output.shape == (1, 4)

    def test_whitespace_handling(self):
        """Test tokens with various whitespace patterns."""
        vocab = {
            0: " ",
            1: "  ",
            2: "   ",
            3: " \t",
            4: "\n"
        }

        prompt = torch.tensor([[0]])
        logits = torch.randn(1, 10)

        output = token_healing(
            torch.tensor([[4, 0]]), logits, vocab,
            max_new_tokens=2, temperature=1.0
        )

        healed = output[0, 1].item()
        # Should match tokens starting with single space
        assert healed in [0, 1, 2, 3]

    def test_punctuation_tokens(self):
        """Test tokens with punctuation."""
        vocab = {
            0: ".",
            1: "...",
            2: ".com",
            3: ",",
            4: "!"
        }

        prompt = torch.tensor([[0]])
        logits = torch.randn(1, 10)

        output = token_healing(
            torch.tensor([[3, 0]]), logits, vocab,
            max_new_tokens=2, temperature=1.0
        )

        healed = output[0, 1].item()
        assert healed in [0, 1, 2]

    def test_extreme_temperature_values(self):
        """Test with extreme temperature values."""
        vocab = {
            0: " t",
            1: " test",
            2: " temp"
        }

        prompt = torch.tensor([[0]])
        logits = torch.randn(1, 10)

        # Very low temperature
        output_low = token_healing(
            torch.tensor([[1, 0]]), logits.clone(), vocab,
            max_new_tokens=2, temperature=0.1
        )

        # Very high temperature
        output_high = token_healing(
            torch.tensor([[1, 0]]), logits.clone(), vocab,
            max_new_tokens=2, temperature=2.0
        )

        assert output_low.shape == (1, 4)
        assert output_high.shape == (1, 4)

    def test_large_batch_size(self):
        """Test with larger batch size."""
        torch.manual_seed(808)
        batch_size = 8
        vocab = {i: f"token{i}" for i in range(50)}

        prompt = torch.randint(0, 30, (batch_size, 6))
        logits = torch.randn(batch_size, 50)

        output = token_healing(prompt, logits, vocab, max_new_tokens=4, temperature=1.0)

        assert output.shape == (batch_size, 10)

    def test_different_final_tokens_per_batch(self):
        """Test batch with different final tokens requiring different healing."""
        torch.manual_seed(909)
        vocab = {
            0: " a",
            1: " abc",
            2: " ax",
            3: " b",
            4: " bcd",
            5: " by"
        }

        prompt = torch.tensor([
            [0, 0],  # Heal " a"
            [3, 3]   # Heal " b"
        ])
        logits = torch.randn(2, 10)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        assert output.shape == (2, 4)
        # Each batch element should heal independently

    def test_vocabulary_id_gaps(self):
        """Test with non-contiguous vocabulary IDs."""
        vocab = {
            10: " hello",
            20: " help",
            30: " helicopter",
            100: " world"
        }

        prompt = torch.tensor([[100, 10]])
        logits = torch.randn(1, 150)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        healed = output[0, 1].item()
        assert healed in [10, 20, 30]

    def test_exact_match_only_valid(self):
        """Test when only exact match is valid (no extensions)."""
        vocab = {
            0: " unique_token_xyz",
            1: " different",
            2: " another"
        }

        prompt = torch.tensor([[1, 0]])
        logits = torch.randn(1, 10)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        # Should keep token 0 (only valid match is itself)
        assert output[0, 1].item() == 0

    def test_very_long_token_strings(self):
        """Test with very long token strings."""
        vocab = {
            0: " " + "a" * 100,
            1: " " + "a" * 100 + "b",
            2: " " + "b" * 50
        }

        prompt = torch.tensor([[2, 0]])
        logits = torch.randn(1, 10)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        healed = output[0, 1].item()
        assert healed in [0, 1]

    def test_max_new_tokens_boundary(self):
        """Test with various max_new_tokens values."""
        vocab = {i: f"t{i}" for i in range(20)}

        prompt = torch.tensor([[0, 1, 2]])
        logits = torch.randn(1, 20)

        # Generate single token
        output_1 = token_healing(prompt, logits, vocab, max_new_tokens=1, temperature=1.0)
        assert output_1.shape == (1, 4)

        # Generate many tokens
        output_many = token_healing(prompt, logits, vocab, max_new_tokens=20, temperature=1.0)
        assert output_many.shape == (1, 23)

    def test_deterministic_with_seed(self):
        """Test deterministic behavior with same seed."""
        vocab = {i: f"token{i}" for i in range(30)}

        prompt = torch.tensor([[5, 10, 15]])
        logits = torch.randn(1, 30)

        torch.manual_seed(1010)
        output1 = token_healing(prompt.clone(), logits.clone(), vocab, max_new_tokens=5, temperature=1.0)

        torch.manual_seed(1010)
        output2 = token_healing(prompt.clone(), logits.clone(), vocab, max_new_tokens=5, temperature=1.0)

        assert torch.equal(output1, output2), "Should be deterministic with same seed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
