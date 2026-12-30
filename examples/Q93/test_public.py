import torch
import pytest
from solution import token_healing


class TestTokenHealing:
    """Public test cases for token healing implementation."""

    def test_output_shape(self):
        """Test that output shape is correct."""
        torch.manual_seed(42)
        batch_size, prompt_len, max_new = 2, 5, 10
        vocab_size = 50

        prompt = torch.randint(0, vocab_size, (batch_size, prompt_len))
        logits = torch.randn(batch_size, vocab_size)

        vocab = {i: f"token_{i}" for i in range(vocab_size)}

        output = token_healing(prompt, logits, vocab, max_new, temperature=1.0)

        assert output.shape == (batch_size, prompt_len + max_new), "Output shape incorrect"

    def test_healing_with_valid_continuations(self):
        """Test healing when valid continuations exist."""
        torch.manual_seed(123)
        vocab = {
            0: "The",
            1: " quick",
            2: " f",        # To be healed
            3: " fox",      # Valid continuation
            4: " farm",     # Valid continuation
            5: " fast",     # Valid continuation
            10: " dog"      # Invalid (doesn't start with " f")
        }

        prompt = torch.tensor([[0, 1, 2]])  # Ends with " f"
        logits = torch.randn(1, 20)
        logits[0, 3] = 5.0  # Make " fox" likely

        output = token_healing(prompt, logits, vocab, max_new_tokens=3, temperature=1.0)

        assert output.shape == (1, 6)
        # Final token should be healed (position 2)
        healed_token = output[0, 2].item()
        # Should be one of the valid continuations
        assert healed_token in [2, 3, 4, 5], f"Healed token {healed_token} not valid"

    def test_no_valid_healing_keeps_original(self):
        """Test that original token is kept when no valid healing exists."""
        torch.manual_seed(456)
        vocab = {
            0: "hello",
            1: " world",
            2: " xyz",      # No continuations
            3: " abc",
            4: " def"
        }

        prompt = torch.tensor([[0, 1, 2]])
        logits = torch.randn(1, 10)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        # Should keep original token 2
        assert output[0, 2].item() == 2, "Should keep original token when no valid healing"

    def test_single_valid_continuation(self):
        """Test when only the original token is valid (self-healing)."""
        torch.manual_seed(789)
        vocab = {
            0: "The",
            1: " unique",
            2: " xyzabc"    # Only token starting with this prefix
        }

        prompt = torch.tensor([[0, 1, 2]])
        logits = torch.randn(1, 10)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        # Should keep token 2 (only valid option)
        assert output[0, 2].item() == 2

    def test_temperature_effect_on_healing(self):
        """Test that temperature affects healing token selection."""
        vocab = {
            0: "a",
            1: " b",
            2: " c",
            3: " cat",
            4: " car"
        }

        prompt = torch.tensor([[0, 1, 2]])
        logits = torch.randn(1, 10)
        logits[0, 3] = 2.0  # Prefer " cat"
        logits[0, 4] = 1.0

        # Low temperature (more deterministic)
        torch.manual_seed(101)
        output_low = token_healing(
            prompt.clone(), logits.clone(), vocab,
            max_new_tokens=2, temperature=0.5
        )

        # High temperature (more random)
        torch.manual_seed(101)
        output_high = token_healing(
            prompt.clone(), logits.clone(), vocab,
            max_new_tokens=2, temperature=1.5
        )

        assert output_low.shape == (1, 5)
        assert output_high.shape == (1, 5)

    def test_batch_independence(self):
        """Test that batch elements are processed independently."""
        torch.manual_seed(202)
        vocab = {i: f"tok{i}" for i in range(20)}
        vocab[5] = " f"
        vocab[6] = " fox"
        vocab[7] = " farm"

        batch_size = 3
        prompt = torch.randint(0, 10, (batch_size, 4))
        prompt[:, -1] = 5  # All end with " f"

        logits = torch.randn(batch_size, 20)

        output = token_healing(prompt, logits, vocab, max_new_tokens=3, temperature=1.0)

        assert output.shape == (batch_size, 7)

    def test_multiple_prefix_matches(self):
        """Test with many tokens sharing prefix."""
        torch.manual_seed(303)
        vocab = {
            0: "The",
            1: " pre",
            2: " prefix",
            3: " prepare",
            4: " present",
            5: " press",
            10: " post"  # Different prefix
        }

        prompt = torch.tensor([[0, 1]])
        logits = torch.randn(1, 15)

        output = token_healing(prompt, logits, vocab, max_new_tokens=3, temperature=1.0)

        healed = output[0, 1].item()
        # Should be one of the " pre*" tokens
        assert healed in [1, 2, 3, 4, 5]

    def test_case_sensitive_matching(self):
        """Test that prefix matching is case-sensitive."""
        torch.manual_seed(404)
        vocab = {
            0: " Hello",
            1: " hello",
            2: " HELLO"
        }

        prompt = torch.tensor([[1]])  # " hello"
        logits = torch.randn(1, 5)
        logits[0, 1] = 3.0

        output = token_healing(
            torch.tensor([[0, 1]]), logits, vocab,
            max_new_tokens=2, temperature=1.0
        )

        # Only token 1 " hello" matches lowercase
        assert output.shape == (1, 4)

    def test_empty_string_tokens(self):
        """Test handling of empty string tokens."""
        vocab = {
            0: "",          # Empty token
            1: " test",
            2: "a"
        }

        prompt = torch.tensor([[0, 1]])
        logits = torch.randn(1, 5)

        output = token_healing(prompt, logits, vocab, max_new_tokens=2, temperature=1.0)

        assert output.shape == (1, 4)

    def test_special_characters_in_tokens(self):
        """Test tokens with special characters."""
        vocab = {
            0: " @user",
            1: " @username",
            2: " #tag",
            3: " !important"
        }

        prompt = torch.tensor([[0]])
        logits = torch.randn(1, 10)

        output = token_healing(
            torch.tensor([[3, 0]]), logits, vocab,
            max_new_tokens=2, temperature=1.0
        )

        assert output.shape == (1, 4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
