"""
Private evaluation script for KV Cache Quantization
Comprehensive tests with strict tolerance (atol=1e-5)
"""

import pytest
import torch
import numpy as np
from solution import QuantizedKVCache, create_quantized_kv_cache


class TestQuantizedKVCachePrivate:
    """Private test suite with comprehensive edge cases"""

    def test_per_channel_granularity_accuracy(self):
        """Test per-channel quantization preserves channel-wise precision"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=4,
            head_dim=16,
            max_seq_len=64,
            dtype=torch.float32
        )

        # Create data with varying magnitudes per channel
        keys = torch.randn(2, 4, 8, 16)
        for d in range(16):
            keys[:, :, :, d] *= (d + 1) * 0.5  # Different scale per channel

        values = torch.randn(2, 4, 8, 16)

        cache.append(0, keys, values, method='int8', granularity='per_channel')

        k_deq, v_deq = cache.get_kv(0)

        # Per-channel should preserve each channel accurately
        for d in range(16):
            channel_error = (k_deq[:, :, :, d] - keys[:, :, :, d]).abs().max()
            channel_max = keys[:, :, :, d].abs().max()
            if channel_max > 1e-6:
                rel_error = channel_error / channel_max
                assert rel_error < 0.02, f"Channel {d} error too high: {rel_error}"

    def test_int4_memory_efficiency(self):
        """Test INT4 achieves ~4x memory reduction"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=8,
            head_dim=32,
            max_seq_len=128,
            dtype=torch.float16
        )

        keys = torch.randn(1, 8, 64, 32, dtype=torch.float16)
        values = torch.randn(1, 8, 64, 32, dtype=torch.float16)

        cache.append(0, keys, values, method='int4', granularity='per_token')

        saved_ratio = cache.memory_saved_ratio()
        # INT4 should save close to 75%
        assert 0.70 < saved_ratio < 0.78, f"INT4 memory savings {saved_ratio} not in expected range"

    def test_extreme_outliers_clipping(self):
        """Test quantization handles extreme outliers correctly"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=2,
            head_dim=8,
            max_seq_len=16,
            dtype=torch.float32
        )

        # Create tensor with extreme outliers
        keys = torch.randn(1, 2, 8, 8)
        keys[0, 0, 0, 0] = 1000.0  # Extreme outlier
        keys[0, 1, 7, 7] = -1000.0

        values = torch.randn(1, 2, 8, 8)

        cache.append(0, keys, values, method='int8', granularity='per_token')

        k_deq, v_deq = cache.get_kv(0)

        # Should not produce NaN or Inf
        assert not torch.isnan(k_deq).any()
        assert not torch.isinf(k_deq).any()
        assert not torch.isnan(v_deq).any()
        assert not torch.isinf(v_deq).any()

    # test_mixed_precision_input moved to corrected_test.py (see ../../editorial/history/Q84.md).

    def test_attention_with_causal_mask(self):
        """Test attention computation with causal masking"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=2,
            head_dim=8,
            max_seq_len=32,
            dtype=torch.float32
        )

        keys = torch.randn(1, 2, 12, 8)
        values = torch.randn(1, 2, 12, 8)
        cache.append(0, keys, values, method='int8', granularity='per_token')

        query = torch.randn(1, 2, 3, 8)

        # Create causal mask
        S_q = 3
        S_kv = 12
        mask = torch.triu(torch.full((S_q, S_kv), float('-inf')), diagonal=S_kv - S_q + 1)
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, S_q, S_kv)

        output = cache.compute_attention(0, query, mask=mask)

        # Verify output shape
        assert output.shape == (1, 2, 3, 8)

        # Compute baseline
        scale = 8 ** -0.5
        scores = torch.matmul(query, keys.transpose(-2, -1)) * scale
        scores = scores + mask
        attn_weights = torch.softmax(scores, dim=-1)
        expected_output = torch.matmul(attn_weights, values)

        # Should match closely
        rmse = torch.sqrt(((output - expected_output) ** 2).mean())
        assert rmse < 0.01

    def test_large_batch_size(self):
        """Test quantization with large batch size"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=4,
            head_dim=16,
            max_seq_len=128,
            dtype=torch.float32
        )

        batch_size = 16
        keys = torch.randn(batch_size, 4, 8, 16)
        values = torch.randn(batch_size, 4, 8, 16)

        cache.append(0, keys, values, method='int8', granularity='per_token')

        k_deq, v_deq = cache.get_kv(0)

        assert k_deq.shape == (batch_size, 4, 8, 16)
        assert v_deq.shape == (batch_size, 4, 8, 16)

        # Check quantization error per batch element
        for b in range(batch_size):
            error = (k_deq[b] - keys[b]).abs().max() / keys[b].abs().max()
            assert error < 0.02

    def test_sequential_append_different_batch_sizes(self):
        """Test appending with consistent batch size"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=2,
            head_dim=4,
            max_seq_len=64,
            dtype=torch.float32
        )

        # First append
        keys1 = torch.randn(2, 2, 4, 4)
        values1 = torch.randn(2, 2, 4, 4)
        cache.append(0, keys1, values1, method='int8', granularity='per_tensor')

        # Second append with same batch size
        keys2 = torch.randn(2, 2, 3, 4)
        values2 = torch.randn(2, 2, 3, 4)
        cache.append(0, keys2, values2, method='int8', granularity='per_tensor')

        k_deq, v_deq = cache.get_kv(0)

        assert k_deq.shape == (2, 2, 7, 4)
        assert v_deq.shape == (2, 2, 7, 4)

    def test_int4_all_granularities(self):
        """Test INT4 with all granularity options"""
        for granularity in ['per_tensor', 'per_token', 'per_channel']:
            cache = QuantizedKVCache(
                num_layers=1,
                num_heads=2,
                head_dim=8,
                max_seq_len=32,
                dtype=torch.float32
            )

            keys = torch.randn(1, 2, 6, 8)
            values = torch.randn(1, 2, 6, 8)

            cache.append(0, keys, values, method='int4', granularity=granularity)

            k_deq, v_deq = cache.get_kv(0)

            assert k_deq.shape == keys.shape, f"Failed for {granularity}"
            assert v_deq.shape == values.shape, f"Failed for {granularity}"

            # INT4 tolerance
            error = (k_deq - keys).abs().max() / keys.abs().max()
            assert error < 0.15, f"INT4 {granularity} error too high: {error}"

    def test_very_small_values(self):
        """Test quantization of very small values near zero"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=1,
            head_dim=4,
            max_seq_len=8,
            dtype=torch.float32
        )

        # Very small values
        keys = torch.randn(1, 1, 4, 4) * 1e-4
        values = torch.randn(1, 1, 4, 4) * 1e-4

        cache.append(0, keys, values, method='int8', granularity='per_tensor')

        k_deq, v_deq = cache.get_kv(0)

        # Absolute error should be small
        assert (k_deq - keys).abs().max() < 1e-5
        assert (v_deq - values).abs().max() < 1e-5

    def test_per_token_scale_concatenation(self):
        """Test that per-token scales concatenate correctly"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=2,
            head_dim=4,
            max_seq_len=32,
            dtype=torch.float32
        )

        # First append: 5 tokens
        keys1 = torch.randn(1, 2, 5, 4)
        values1 = torch.randn(1, 2, 5, 4)
        cache.append(0, keys1, values1, method='int8', granularity='per_token')

        # Second append: 3 tokens
        keys2 = torch.randn(1, 2, 3, 4)
        values2 = torch.randn(1, 2, 3, 4)
        cache.append(0, keys2, values2, method='int8', granularity='per_token')

        # Check scales shape (should have 8 scales for 8 tokens)
        k_scales = cache.keys_quant[0]['scales']
        assert k_scales.shape[2] == 8, "Scales not concatenated correctly"

        # Verify reconstruction
        k_deq, v_deq = cache.get_kv(0)
        expected_keys = torch.cat([keys1, keys2], dim=2)

        error = (k_deq - expected_keys).abs().max() / expected_keys.abs().max()
        assert error < 0.02

    def test_attention_numerical_stability(self):
        """Test attention computation is numerically stable"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=4,
            head_dim=64,
            max_seq_len=128,
            dtype=torch.float32
        )

        # Large sequence length
        keys = torch.randn(1, 4, 100, 64)
        values = torch.randn(1, 4, 100, 64)
        cache.append(0, keys, values, method='int8', granularity='per_token')

        query = torch.randn(1, 4, 5, 64)
        output = cache.compute_attention(0, query)

        # No NaN or Inf
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

        # Output magnitude reasonable
        assert output.abs().max() < 100.0

    # test_int4_packing_correctness moved to corrected_test.py (see ../../editorial/history/Q84.md).

    def test_empty_then_append(self):
        """Test appending to empty cache"""
        cache = QuantizedKVCache(
            num_layers=3,
            num_heads=2,
            head_dim=4,
            max_seq_len=32,
            dtype=torch.float32
        )

        # Initially empty
        assert cache.seq_lengths[0] == 0

        # First append
        keys = torch.randn(1, 2, 5, 4)
        values = torch.randn(1, 2, 5, 4)
        cache.append(0, keys, values, method='int8', granularity='per_tensor')

        assert cache.seq_lengths[0] == 5

        k, v = cache.get_kv(0)
        assert k.shape[2] == 5

    def test_method_mismatch_error(self):
        """Test that mixing quantization methods raises error"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=2,
            head_dim=4,
            max_seq_len=32,
            dtype=torch.float32
        )

        keys1 = torch.randn(1, 2, 4, 4)
        values1 = torch.randn(1, 2, 4, 4)
        cache.append(0, keys1, values1, method='int8', granularity='per_tensor')

        keys2 = torch.randn(1, 2, 2, 4)
        values2 = torch.randn(1, 2, 2, 4)

        # Should raise error when trying to append with different method
        with pytest.raises(ValueError):
            cache.append(0, keys2, values2, method='int4', granularity='per_tensor')

    def test_granularity_mismatch_error(self):
        """Test that mixing granularities raises error"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=2,
            head_dim=4,
            max_seq_len=32,
            dtype=torch.float32
        )

        keys1 = torch.randn(1, 2, 4, 4)
        values1 = torch.randn(1, 2, 4, 4)
        cache.append(0, keys1, values1, method='int8', granularity='per_token')

        keys2 = torch.randn(1, 2, 2, 4)
        values2 = torch.randn(1, 2, 2, 4)

        # Should raise error
        with pytest.raises(ValueError):
            cache.append(0, keys2, values2, method='int8', granularity='per_tensor')

    def test_invalid_layer_retrieval(self):
        """Test retrieving from non-existent layer raises error"""
        cache = QuantizedKVCache(
            num_layers=2,
            num_heads=2,
            head_dim=4,
            max_seq_len=16,
            dtype=torch.float32
        )

        with pytest.raises(ValueError):
            cache.get_kv(0)  # Layer 0 not initialized

    def test_stress_large_sequence(self):
        """Stress test with large sequence length"""
        cache = QuantizedKVCache(
            num_layers=1,
            num_heads=8,
            head_dim=64,
            max_seq_len=4096,
            dtype=torch.float16
        )

        # Add large sequence in chunks
        for _ in range(10):
            keys = torch.randn(1, 8, 100, 64, dtype=torch.float16)
            values = torch.randn(1, 8, 100, 64, dtype=torch.float16)
            cache.append(0, keys, values, method='int8', granularity='per_token')

        k, v = cache.get_kv(0)
        assert k.shape[2] == 1000
        assert v.shape[2] == 1000

        # Compute attention with full sequence
        query = torch.randn(1, 8, 1, 64, dtype=torch.float16)
        output = cache.compute_attention(0, query)
        assert output.shape == (1, 8, 1, 64)
        assert not torch.isnan(output).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
