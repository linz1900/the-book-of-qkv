import torch
import pytest
from solution import AdvancedMultiHeadAttention


class TestAdvancedMultiHeadAttention:
    """Public test cases for Advanced Multi-Head Attention."""

    def test_basic_functionality(self):
        """Test basic multi-head attention with standard configuration."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(
            d_model=512,
            num_heads=8,
            dropout=0.1
        )

        query = torch.randn(32, 10, 512)
        key = value = torch.randn(32, 20, 512)

        output = mha.forward(query, key, value)

        assert output.shape == (32, 10, 512), f"Expected shape (32, 10, 512), got {output.shape}"
        assert not torch.isnan(output).any(), "Output contains NaN values"
        assert not torch.isinf(output).any(), "Output contains Inf values"

    def test_custom_head_dimensions(self):
        """Test with custom head dimensions larger than default."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(
            d_model=512,
            num_heads=8,
            head_dim=128  # 128 * 8 = 1024 > 512
        )

        query = torch.randn(16, 5, 512)
        output = mha.forward(query, query, query)

        assert output.shape == (16, 5, 512), f"Expected shape (16, 5, 512), got {output.shape}"

    def test_without_output_projection(self):
        """Test multi-head attention without output projection."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(
            d_model=512,
            num_heads=8,
            head_dim=64,  # 64 * 8 = 512
            output_projection=False
        )

        query = torch.randn(8, 10, 512)
        output = mha.forward(query, query, query)

        assert output.shape == (8, 10, 512), f"Expected shape (8, 10, 512), got {output.shape}"

    def test_with_attention_mask(self):
        """Test multi-head attention with causal mask."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=4)

        query = torch.randn(4, 6, 256)
        key = value = torch.randn(4, 10, 256)

        # Causal mask (upper triangular - mask future positions)
        mask = torch.triu(torch.ones(6, 10), diagonal=1).bool()
        output = mha.forward(query, key, value, mask=mask)

        assert output.shape == (4, 6, 256), f"Expected shape (4, 6, 256), got {output.shape}"
        assert not torch.isnan(output).any(), "Output contains NaN values with mask"

    def test_return_attention_weights(self):
        """Test returning attention weights."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4)

        query = key = value = torch.randn(2, 8, 128)
        output, attention = mha.forward(query, key, value, return_attention=True)

        assert output.shape == (2, 8, 128), f"Expected output shape (2, 8, 128), got {output.shape}"
        assert attention.shape == (2, 4, 8, 8), f"Expected attention shape (2, 4, 8, 8), got {attention.shape}"

        # Verify attention weights sum to 1 along last dimension
        attention_sum = attention.sum(dim=-1)
        assert torch.allclose(attention_sum, torch.ones_like(attention_sum), atol=1e-5), \
            "Attention weights don't sum to 1"

    def test_unbatched_input(self):
        """Test with unbatched 2D inputs."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)

        # 2D inputs (seq_len, d_model)
        query = torch.randn(10, 256)
        key = value = torch.randn(15, 256)

        output = mha.forward(query, key, value)

        assert output.shape == (10, 256), f"Expected shape (10, 256), got {output.shape}"

    def test_unbatched_with_attention_return(self):
        """Test unbatched input with attention weight return."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4)

        query = key = value = torch.randn(6, 128)
        output, attention = mha.forward(query, key, value, return_attention=True)

        assert output.shape == (6, 128), f"Expected output shape (6, 128), got {output.shape}"
        assert attention.shape == (4, 6, 6), f"Expected attention shape (4, 6, 6), got {attention.shape}"

    def test_self_attention(self):
        """Test self-attention where Q=K=V."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=512, num_heads=8)

        x = torch.randn(16, 20, 512)
        output = mha.forward(x, x, x)

        assert output.shape == (16, 20, 512), f"Expected shape (16, 20, 512), got {output.shape}"

    def test_cross_attention(self):
        """Test cross-attention where Q differs from K,V."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=4)

        query = torch.randn(8, 10, 256)
        key = value = torch.randn(8, 15, 256)

        output = mha.forward(query, key, value)

        assert output.shape == (8, 10, 256), f"Expected shape (8, 10, 256), got {output.shape}"

    def test_no_bias_configuration(self):
        """Test multi-head attention without bias terms."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(
            d_model=256,
            num_heads=8,
            bias_qkv=False,
            bias_out=False
        )

        query = torch.randn(4, 10, 256)
        output = mha.forward(query, query, query)

        assert output.shape == (4, 10, 256), f"Expected shape (4, 10, 256), got {output.shape}"

        # Verify no bias parameters
        assert mha.q_proj.bias is None, "Q projection should not have bias"
        assert mha.k_proj.bias is None, "K projection should not have bias"
        assert mha.v_proj.bias is None, "V projection should not have bias"
        assert mha.out_proj.bias is None, "Output projection should not have bias"

    def test_different_sequence_lengths(self):
        """Test with different query and key/value sequence lengths."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=512, num_heads=8)

        query = torch.randn(16, 25, 512)
        key = value = torch.randn(16, 50, 512)

        output = mha.forward(query, key, value)

        assert output.shape == (16, 25, 512), f"Expected shape (16, 25, 512), got {output.shape}"

    def test_batched_mask(self):
        """Test with batch-specific masks."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4)

        batch_size = 4
        seq_len = 8
        query = key = value = torch.randn(batch_size, seq_len, 128)

        # Different mask for each batch
        mask = torch.rand(batch_size, seq_len, seq_len) > 0.5

        output = mha.forward(query, key, value, mask=mask)

        assert output.shape == (batch_size, seq_len, 128), \
            f"Expected shape ({batch_size}, {seq_len}, 128), got {output.shape}"

    def test_zero_dropout(self):
        """Test with zero dropout (deterministic behavior)."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(
            d_model=256,
            num_heads=8,
            dropout=0.0
        )

        query = torch.randn(8, 10, 256)

        # Should get same output for same input
        output1 = mha.forward(query, query, query)
        output2 = mha.forward(query, query, query)

        assert torch.allclose(output1, output2), "Outputs should be identical with dropout=0"

    def test_attention_weights_properties(self):
        """Test properties of attention weights."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4, dropout=0.0)
        mha.eval()  # Disable dropout for testing

        query = key = value = torch.randn(2, 6, 128)
        _, attention = mha.forward(query, key, value, return_attention=True)

        # Check shape
        assert attention.shape == (2, 4, 6, 6), f"Expected shape (2, 4, 6, 6), got {attention.shape}"

        # Check attention weights are non-negative
        assert (attention >= 0).all(), "Attention weights should be non-negative"

        # Check attention weights sum to 1 for each query position
        attention_sum = attention.sum(dim=-1)
        assert torch.allclose(attention_sum, torch.ones_like(attention_sum), atol=1e-5), \
            "Attention weights should sum to 1 along key dimension"

    def test_gradient_flow(self):
        """Test that gradients flow properly through the network."""
        torch.manual_seed(42)

        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)

        query = torch.randn(4, 10, 256, requires_grad=True)
        key = value = torch.randn(4, 10, 256, requires_grad=True)

        output = mha.forward(query, key, value)
        loss = output.sum()
        loss.backward()

        # Check that gradients exist
        assert query.grad is not None, "Query should have gradients"
        assert key.grad is not None, "Key should have gradients"
        assert value.grad is not None, "Value should have gradients"

        # Check that gradients are not all zeros
        assert not torch.allclose(query.grad, torch.zeros_like(query.grad)), \
            "Query gradients should not be all zeros"

    def test_invalid_d_model(self):
        """Test error handling for invalid d_model."""
        with pytest.raises(ValueError, match="d_model must be positive"):
            AdvancedMultiHeadAttention(d_model=0, num_heads=8)

        with pytest.raises(ValueError, match="d_model must be positive"):
            AdvancedMultiHeadAttention(d_model=-512, num_heads=8)

    def test_invalid_num_heads(self):
        """Test error handling for invalid num_heads."""
        with pytest.raises(ValueError, match="num_heads must be positive"):
            AdvancedMultiHeadAttention(d_model=512, num_heads=0)

        with pytest.raises(ValueError, match="num_heads must be positive"):
            AdvancedMultiHeadAttention(d_model=512, num_heads=-8)

    def test_invalid_dropout(self):
        """Test error handling for invalid dropout."""
        with pytest.raises(ValueError, match="dropout must be in"):
            AdvancedMultiHeadAttention(d_model=512, num_heads=8, dropout=-0.1)

        with pytest.raises(ValueError, match="dropout must be in"):
            AdvancedMultiHeadAttention(d_model=512, num_heads=8, dropout=1.0)

    def test_indivisible_d_model(self):
        """Test error when d_model not divisible by num_heads without explicit head_dim."""
        with pytest.raises(ValueError, match="d_model .* must be divisible by num_heads"):
            AdvancedMultiHeadAttention(d_model=512, num_heads=7)

    def test_output_projection_false_dimension_mismatch(self):
        """Test error when output_projection=False but dimensions don't match."""
        with pytest.raises(ValueError, match="num_heads \\* head_dim .* must equal d_model"):
            AdvancedMultiHeadAttention(
                d_model=512,
                num_heads=8,
                head_dim=128,  # 8 * 128 = 1024 != 512
                output_projection=False
            )

    def test_invalid_input_dimensions(self):
        """Test error handling for invalid input tensor dimensions."""
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)

        # 1D tensor should fail
        with pytest.raises(ValueError, match="Expected 3D tensors"):
            query = torch.randn(256)
            mha.forward(query, query, query)

        # 4D tensor should fail
        with pytest.raises(ValueError, match="Expected 3D tensors"):
            query = torch.randn(2, 10, 256, 1)
            mha.forward(query, query, query)

    def test_mismatched_embedding_dimensions(self):
        """Test error when input embedding dimension doesn't match d_model."""
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)

        query = torch.randn(4, 10, 128)  # Wrong embedding dim
        key = value = torch.randn(4, 10, 256)

        with pytest.raises(ValueError, match="Query embedding dim"):
            mha.forward(query, key, value)

    def test_mismatched_key_value_lengths(self):
        """Test error when key and value have different sequence lengths."""
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)

        query = torch.randn(4, 10, 256)
        key = torch.randn(4, 15, 256)
        value = torch.randn(4, 20, 256)  # Different from key

        with pytest.raises(ValueError, match="Key and Value must have same sequence length"):
            mha.forward(query, key, value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
