"""Focused counterparts of upstream tests whose conditions were inconsistent."""
import torch
import pytest
from solution import *


# Adapted from test_case_public.py
def test_memory_savings():
    """Test memory savings calculation"""
    cache = QuantizedKVCache(
        num_layers=2,
        num_heads=4,
        head_dim=8,
        max_seq_len=64,
        dtype=torch.float16
    )

    keys = torch.randn(1, 4, 16, 8, dtype=torch.float16)
    values = torch.randn(1, 4, 16, 8, dtype=torch.float16)

    # Include the two-byte scale for eight INT8 values.
    cache.append(0, keys, values, method='int8', granularity='per_token')
    cache.append(1, keys, values, method='int8', granularity='per_token')

    saved_ratio = cache.memory_saved_ratio()
    stored = sum(block[name].nbytes
                 for table in (cache.keys_quant, cache.values_quant)
                 for block in table.values() for name in ("data", "scales"))
    assert stored == 2 * 2 * 4 * 16 * (8 + 2)
    assert saved_ratio == pytest.approx(1 - stored / (2 * (keys.nbytes + values.nbytes)))
    assert saved_ratio == pytest.approx(1 - (8 + 2)/16)


# Adapted from eval_script_private.py
def test_int4_packing_correctness():
    """Check the two nibbles of each byte and rounding of off-grid values."""
    cache = QuantizedKVCache(
        num_layers=1,
        num_heads=1,
        head_dim=8,
        max_seq_len=16,
        dtype=torch.float32
    )

    # The step is one, so 3.5 is halfway between grid points.
    keys = torch.tensor([[[[0.0, 0.7, -0.7, 0.35, -0.35, 0.14, -0.14, 0.0]]]]) * 10.0
    values = torch.randn(1, 1, 1, 8)

    cache.append(0, keys, values, method='int4', granularity='per_tensor')

    k_deq, v_deq = cache.get_kv(0)

    # Quantized pairs (0,7), (-7,4), (-4,1), (-1,0) have offset 8.
    packed = cache.keys_quant[0]["data"]
    assert packed.dtype == torch.uint8
    assert packed.flatten().tolist() == [0xF8, 0xC1, 0x94, 0x87]
    assert k_deq.shape == keys.shape
    rel_error = (k_deq - keys).abs().max() / (keys.abs().max() + 1e-8)
    assert torch.equal(k_deq,keys.round())
    assert rel_error == pytest.approx(0.5/7)


# Adapted from eval_script_private.py
def test_mixed_precision_input():
    """Test handling of mixed FP32/FP16 input"""
    cache = QuantizedKVCache(
        num_layers=1,
        num_heads=2,
        head_dim=4,
        max_seq_len=16,
        dtype=torch.float16
    )

    # Input as FP32
    keys_fp32 = torch.randn(1, 2, 4, 4, dtype=torch.float32)
    values_fp32 = torch.randn(1, 2, 4, 4, dtype=torch.float32)

    cache.append(0, keys_fp32, values_fp32, method='int8', granularity='per_tensor')

    k_deq, v_deq = cache.get_kv(0)

    # Output should be FP16
    assert k_deq.dtype == torch.float16
    assert v_deq.dtype == torch.float16

    # The scale is itself stored at half precision. Check both paths.
    for original, restored in [(keys_fp32, k_deq), (values_fp32, v_deq)]:
        scale = (original.abs().amax()/127).half().float()
        expected = (torch.round(original/scale).clamp(-127,127)*scale).half()
        assert torch.equal(restored, expected)
