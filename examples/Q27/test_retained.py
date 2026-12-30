"""Tests adapted for pytest from Q27, eval_script_private.py.
JonnesLin / mle-leetcode · © 2026 MLE-Leetcode Contributors.
https://github.com/JonnesLin/mle-leetcode/tree/490385044b103e4dd599150183e14b05d00c9ab3
CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/
Merged for local use, omitting standalone runners and superseded cases.
"""

import os
import pytest


# eval_script_private.py
import torch
import torch.nn as nn
import pytest
import math
from solution import AdvancedMultiHeadAttention


class TestAdvancedMultiHeadAttentionPrivate:
    """Private evaluation test cases with comprehensive edge cases and correctness checks."""

    def test_attention_score_scaling(self):
        """Verify attention scores are properly scaled by sqrt(head_dim)."""
        torch.manual_seed(123)
        head_dim = 64
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=4, head_dim=head_dim, dropout=0.0)
        mha.eval()
        query = torch.randn(1, 2, 256)
        key = value = torch.randn(1, 2, 256)
        _, attention = mha.forward(query, key, value, return_attention=True)
        q = mha.q_proj(query)
        k = mha.k_proj(key)
        q = q.view(1, 2, 4, head_dim).transpose(1, 2)
        k = k.view(1, 2, 4, head_dim).transpose(1, 2)
        manual_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        manual_attention = torch.softmax(manual_scores, dim=-1)
        assert torch.allclose(attention, manual_attention, atol=1e-05), "Attention weights don't match manually computed values"

    def test_mask_effectiveness(self):
        """Verify mask properly zeros out attention to masked positions."""
        torch.manual_seed(456)
        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4, dropout=0.0)
        mha.eval()
        seq_len = 5
        query = key = value = torch.randn(1, seq_len, 128)
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool)
        mask[:, 3:] = True
        _, attention = mha.forward(query, key, value, mask=mask, return_attention=True)
        masked_attention = attention[0, :, :, 3:]
        assert torch.allclose(masked_attention, torch.zeros_like(masked_attention), atol=1e-06), 'Masked positions should have zero attention'
        unmasked_sum = attention[0, :, :, :3].sum(dim=-1)
        assert torch.allclose(unmasked_sum, torch.ones_like(unmasked_sum), atol=1e-05), 'Unmasked attention should sum to 1'

    def test_causal_mask_correctness(self):
        """Verify causal masking prevents attending to future positions."""
        torch.manual_seed(789)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8, dropout=0.0)
        mha.eval()
        seq_len = 6
        query = key = value = torch.randn(2, seq_len, 256)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        _, attention = mha.forward(query, key, value, mask=causal_mask, return_attention=True)
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                future_attention = attention[:, :, i, j]
                assert torch.allclose(future_attention, torch.zeros_like(future_attention), atol=1e-06), f'Position {i} should not attend to future position {j}'

    def test_different_head_dimensions_correctness(self):
        """Test correctness with various head dimension configurations."""
        torch.manual_seed(321)
        configs = [(512, 8, 32), (512, 8, 64), (512, 4, 256), (256, 2, 192)]
        for d_model, num_heads, head_dim in configs:
            mha = AdvancedMultiHeadAttention(d_model=d_model, num_heads=num_heads, head_dim=head_dim)
            query = torch.randn(4, 10, d_model)
            output = mha.forward(query, query, query)
            assert output.shape == (4, 10, d_model), f'Failed for config: d_model={d_model}, num_heads={num_heads}, head_dim={head_dim}'
            assert not torch.isnan(output).any() and (not torch.isinf(output).any()), f'Invalid output for config: d_model={d_model}, num_heads={num_heads}, head_dim={head_dim}'

    def test_output_projection_toggle(self):
        """Compare outputs with and without output projection."""
        torch.manual_seed(654)
        d_model = 512
        num_heads = 8
        head_dim = 64
        mha_with_proj = AdvancedMultiHeadAttention(d_model=d_model, num_heads=num_heads, head_dim=head_dim, output_projection=True)
        mha_without_proj = AdvancedMultiHeadAttention(d_model=d_model, num_heads=num_heads, head_dim=head_dim, output_projection=False)
        query = torch.randn(4, 10, d_model)
        output_with = mha_with_proj.forward(query, query, query)
        output_without = mha_without_proj.forward(query, query, query)
        assert output_with.shape == (4, 10, d_model)
        assert output_without.shape == (4, 10, d_model)
        assert not torch.allclose(output_with, output_without, atol=0.001), 'Outputs should differ with/without output projection'

    def test_bias_configuration_effects(self):
        """Verify bias parameters exist or not based on configuration."""
        configs = [(True, True), (True, False), (False, True), (False, False)]
        for bias_qkv, bias_out in configs:
            mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8, bias_qkv=bias_qkv, bias_out=bias_out)
            if bias_qkv:
                assert mha.q_proj.bias is not None, 'Q projection should have bias'
                assert mha.k_proj.bias is not None, 'K projection should have bias'
                assert mha.v_proj.bias is not None, 'V projection should have bias'
            else:
                assert mha.q_proj.bias is None, 'Q projection should not have bias'
                assert mha.k_proj.bias is None, 'K projection should not have bias'
                assert mha.v_proj.bias is None, 'V projection should not have bias'
            if bias_out:
                assert mha.out_proj.bias is not None, 'Output projection should have bias'
            else:
                assert mha.out_proj.bias is None, 'Output projection should not have bias'

    def test_dropout_effect(self):
        """Verify dropout affects training mode but not eval mode."""
        torch.manual_seed(987)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8, dropout=0.5)
        query = torch.randn(8, 10, 256)
        mha.train()
        output1 = mha.forward(query, query, query)
        output2 = mha.forward(query, query, query)
        assert not torch.allclose(output1, output2, atol=1e-05), 'Training mode outputs should differ due to dropout'
        mha.eval()
        output3 = mha.forward(query, query, query)
        output4 = mha.forward(query, query, query)
        assert torch.allclose(output3, output4), 'Eval mode outputs should be identical (no dropout)'

    def test_large_sequence_length(self):
        """Test with very long sequences."""
        torch.manual_seed(111)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)
        seq_len = 512
        query = torch.randn(2, seq_len, 256)
        key = value = torch.randn(2, seq_len, 256)
        output, attention = mha.forward(query, key, value, return_attention=True)
        assert output.shape == (2, seq_len, 256)
        assert attention.shape == (2, 8, seq_len, seq_len)
        attention_sum = attention.sum(dim=-1)
        assert torch.allclose(attention_sum, torch.ones_like(attention_sum), atol=0.0001)

    def test_single_head_attention(self):
        """Test with single attention head (num_heads=1)."""
        torch.manual_seed(222)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=1, dropout=0.0)
        query = torch.randn(4, 8, 256)
        output, attention = mha.forward(query, query, query, return_attention=True)
        assert output.shape == (4, 8, 256)
        assert attention.shape == (4, 1, 8, 8)

    def test_many_heads(self):
        """Test with many attention heads."""
        torch.manual_seed(333)
        mha = AdvancedMultiHeadAttention(d_model=512, num_heads=32, dropout=0.0)
        query = torch.randn(2, 10, 512)
        output, attention = mha.forward(query, query, query, return_attention=True)
        assert output.shape == (2, 10, 512)
        assert attention.shape == (2, 32, 10, 10)

    def test_attention_identity_property(self):
        """Test that uniform attention approximates mean pooling."""
        torch.manual_seed(444)
        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4, dropout=0.0)
        mha.eval()
        base_vector = torch.randn(1, 128)
        query = base_vector.repeat(1, 5, 1)
        key = value = base_vector.repeat(1, 5, 1)
        output, attention = mha.forward(query, key, value, return_attention=True)
        expected_attention = torch.ones_like(attention) / 5
        assert torch.allclose(attention, expected_attention, atol=0.1), 'Attention should be uniform for identical inputs'

    def test_numerical_stability_extreme_values(self):
        """Test numerical stability with extreme input values."""
        torch.manual_seed(555)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8, dropout=0.0)
        mha.eval()
        query = torch.randn(4, 10, 256) * 100
        key = value = torch.randn(4, 10, 256) * 100
        output = mha.forward(query, key, value)
        assert not torch.isnan(output).any(), 'Output contains NaN with large values'
        assert not torch.isinf(output).any(), 'Output contains Inf with large values'
        query = torch.randn(4, 10, 256) * 0.01
        key = value = torch.randn(4, 10, 256) * 0.01
        output = mha.forward(query, key, value)
        assert not torch.isnan(output).any(), 'Output contains NaN with small values'
        assert not torch.isinf(output).any(), 'Output contains Inf with small values'

    def test_batch_independence(self):
        """Verify that different batch items are processed independently."""
        torch.manual_seed(666)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8, dropout=0.0)
        mha.eval()
        query_batch = torch.randn(4, 10, 256)
        output_batch = mha.forward(query_batch, query_batch, query_batch)
        outputs_individual = []
        for i in range(4):
            query_single = query_batch[i:i + 1]
            output_single = mha.forward(query_single, query_single, query_single)
            outputs_individual.append(output_single)
        output_individual_stacked = torch.cat(outputs_individual, dim=0)
        assert torch.allclose(output_batch, output_individual_stacked, atol=1e-05), 'Batch processing should match individual processing'

    def test_float_mask_addition(self):
        """Test float mask (additive masking)."""
        torch.manual_seed(777)
        mha = AdvancedMultiHeadAttention(d_model=128, num_heads=4, dropout=0.0)
        mha.eval()
        query = key = value = torch.randn(2, 6, 128)
        mask = torch.zeros(6, 6)
        mask[:, 3:] = float('-inf')
        _, attention = mha.forward(query, key, value, mask=mask, return_attention=True)
        masked_attention = attention[:, :, :, 3:]
        assert torch.allclose(masked_attention, torch.zeros_like(masked_attention), atol=1e-06), 'Float mask should zero out specified positions'

    def test_parameter_count(self):
        """Verify the correct number of parameters."""
        configs = [(512, 8, None, True, True, True), (512, 8, 128, True, True, True), (512, 8, 64, False, False, True), (512, 8, 64, True, True, False)]
        for d_model, num_heads, head_dim, bias_qkv, bias_out, output_proj in configs:
            if head_dim is None:
                head_dim = d_model // num_heads
            inner_dim = num_heads * head_dim
            mha = AdvancedMultiHeadAttention(d_model=d_model, num_heads=num_heads, head_dim=head_dim, bias_qkv=bias_qkv, bias_out=bias_out, output_projection=output_proj)
            total_params = sum((p.numel() for p in mha.parameters()))
            qkv_params = 3 * (d_model * inner_dim + (inner_dim if bias_qkv else 0))
            if output_proj:
                out_params = inner_dim * d_model + (d_model if bias_out else 0)
            else:
                out_params = 0
            expected_params = qkv_params + out_params
            assert total_params == expected_params, f'Parameter count mismatch for config: {(d_model, num_heads, head_dim, bias_qkv, bias_out, output_proj)}'

    def test_edge_case_single_token(self):
        """Test with single token sequence."""
        torch.manual_seed(888)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)
        query = torch.randn(4, 1, 256)
        output, attention = mha.forward(query, query, query, return_attention=True)
        assert output.shape == (4, 1, 256)
        assert attention.shape == (4, 8, 1, 1)
        assert torch.allclose(attention, torch.ones_like(attention)), 'Single token attention should be 1.0'

    def test_gradient_magnitude(self):
        """Test that gradients have reasonable magnitudes."""
        torch.manual_seed(999)
        mha = AdvancedMultiHeadAttention(d_model=256, num_heads=8)
        query = torch.randn(8, 20, 256, requires_grad=True)
        key = value = torch.randn(8, 20, 256, requires_grad=True)
        output = mha.forward(query, key, value)
        loss = output.mean()
        loss.backward()
        assert query.grad.abs().max() < 100, 'Query gradients may be exploding'
        assert key.grad.abs().max() < 100, 'Key gradients may be exploding'
        assert value.grad.abs().max() < 100, 'Value gradients may be exploding'
        assert query.grad.abs().max() > 1e-06, 'Query gradients may be vanishing'
        assert key.grad.abs().max() > 1e-06, 'Key gradients may be vanishing'
        assert value.grad.abs().max() > 1e-06, 'Value gradients may be vanishing'
