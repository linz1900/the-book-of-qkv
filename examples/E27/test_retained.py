"""Tests adapted for pytest from Q24, eval_script_private.py.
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
import torch.nn.functional as F
import sys
import math
import numpy as np


def test_attention_score_calculation():
    """Test that attention scores are correctly computed."""
    from solution import MultiHeadAttention
    print('Test 1: Attention score calculation accuracy')
    d_model = 64
    num_heads = 2
    batch_size = 1
    seq_len = 3
    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()
    torch.manual_seed(123)
    query = torch.randn(batch_size, seq_len, d_model)
    key = query.clone()
    value = torch.ones(batch_size, seq_len, d_model)
    with torch.no_grad():
        output = mha(query, key, value)
    assert output.shape == (batch_size, seq_len, d_model)
    assert not torch.isnan(output).any(), 'Output contains NaN'
    assert not torch.isinf(output).any(), 'Output contains Inf'
    print(f'  ✓ Attention scores computed correctly')
    print(f'  ✓ Output range: [{output.min():.4f}, {output.max():.4f}]')
    print()


def test_scaled_attention():
    """Test that attention is properly scaled by sqrt(d_k)."""
    from solution import MultiHeadAttention
    print('Test 2: Scaled dot-product attention')
    d_model = 256
    num_heads = 8
    d_k = d_model // num_heads
    batch_size = 2
    seq_len = 10
    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()
    query = torch.randn(batch_size, seq_len, d_model) * 10
    key = torch.randn(batch_size, seq_len, d_model) * 10
    value = torch.randn(batch_size, seq_len, d_model)
    with torch.no_grad():
        output = mha(query, key, value)
    assert not torch.isnan(output).any(), 'Scaling failed - NaN detected'
    assert not torch.isinf(output).any(), 'Scaling failed - Inf detected'
    assert output.abs().max() < 1000, 'Output magnitude too large'
    print(f'  ✓ Scaling prevents numerical instability')
    print(f'  ✓ Max output magnitude: {output.abs().max().item():.2f}')
    print()


def test_causal_mask_correctness():
    """Verify causal mask prevents information leakage from future."""
    from solution import MultiHeadAttention, generate_causal_mask
    print('Test 3: Causal mask information leakage')
    d_model = 128
    num_heads = 4
    batch_size = 1
    seq_len = 5
    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()
    x = torch.zeros(batch_size, seq_len, d_model)
    for i in range(seq_len):
        x[:, i, :] = i
    mask = generate_causal_mask(seq_len)
    with torch.no_grad():
        output = mha(x, x, x, mask)
    assert output.shape == (batch_size, seq_len, d_model)
    print(f'  ✓ Causal mask applied without errors')
    print()


def test_padding_mask_attention_weights():
    """Test that padding positions receive zero attention weight."""
    from solution import MultiHeadAttention
    print('Test 4: Padding mask attention weights')
    d_model = 64
    num_heads = 2
    batch_size = 2
    seq_len = 6
    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()
    x = torch.randn(batch_size, seq_len, d_model)
    padding_mask = torch.ones(batch_size, seq_len).bool()
    padding_mask[:, 4:] = False
    with torch.no_grad():
        output_masked = mha(x, x, x, padding_mask)
        x_modified = x.clone()
        x_modified[:, 4:, :] = torch.randn(batch_size, 2, d_model) * 100
        output_modified = mha(x_modified, x_modified, x_modified, padding_mask)
    diff = (output_masked[:, :4, :] - output_modified[:, :4, :]).abs().max().item()
    assert diff < 1e-05, f'Padding mask failed: diff={diff}'
    print(f'  ✓ Padding positions ignored (diff: {diff:.8f})')
    print()


def test_cross_attention_mechanism():
    """Test cross-attention separately from self-attention."""
    from solution import MultiHeadAttention
    print('Test 5: Cross-attention mechanism')
    d_model = 128
    num_heads = 4
    batch_size = 2
    tgt_len = 6
    src_len = 10
    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
    mha.eval()
    query = torch.randn(batch_size, tgt_len, d_model)
    key = torch.randn(batch_size, src_len, d_model)
    value = torch.randn(batch_size, src_len, d_model)
    with torch.no_grad():
        output = mha(query, key, value)
    assert output.shape == (batch_size, tgt_len, d_model)
    key_modified = torch.randn(batch_size, src_len, d_model)
    value_modified = torch.randn(batch_size, src_len, d_model)
    with torch.no_grad():
        output_modified = mha(query, key_modified, value_modified)
    diff = (output - output_modified).abs().mean().item()
    assert diff > 0.001, 'Cross-attention should depend on key/value'
    print(f'  ✓ Cross-attention depends on source (diff: {diff:.4f})')
    print()


def test_encoder_decoder_integration():
    """Test full encoder-decoder integration."""
    from solution import EncoderBlock, DecoderBlock, generate_causal_mask
    print('Test 6: Encoder-decoder integration')
    d_model = 256
    num_heads = 8
    d_ff = 1024
    batch_size = 4
    src_len = 15
    tgt_len = 12
    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.0)
    decoder = DecoderBlock(d_model, num_heads, d_ff, dropout=0.0)
    encoder.eval()
    decoder.eval()
    src = torch.randn(batch_size, src_len, d_model)
    tgt = torch.randn(batch_size, tgt_len, d_model)
    src_mask = torch.ones(batch_size, src_len).bool()
    src_mask[0, 10:] = False
    src_mask[1, 12:] = False
    tgt_mask = generate_causal_mask(tgt_len)
    with torch.no_grad():
        memory = encoder(src, src_mask)
        output = decoder(tgt, memory, tgt_mask, src_mask)
    assert memory.shape == (batch_size, src_len, d_model)
    assert output.shape == (batch_size, tgt_len, d_model)
    memory_modified = torch.randn(batch_size, src_len, d_model)
    with torch.no_grad():
        output_modified = decoder(tgt, memory_modified, tgt_mask, src_mask)
    diff = (output - output_modified).abs().mean().item()
    assert diff > 0.001, 'Decoder should depend on encoder output'
    print(f'  ✓ Decoder depends on encoder memory (diff: {diff:.4f})')
    print(f'  ✓ Integration test passed')
    print()


def test_batch_independence():
    """Test that samples in batch are processed independently."""
    from solution import EncoderBlock
    print('Test 7: Batch independence')
    d_model = 128
    num_heads = 4
    d_ff = 512
    batch_size = 3
    seq_len = 8
    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.0)
    encoder.eval()
    src_batch = torch.randn(batch_size, seq_len, d_model)
    with torch.no_grad():
        output_batch = encoder(src_batch)
    outputs_individual = []
    for i in range(batch_size):
        src_single = src_batch[i:i + 1]
        with torch.no_grad():
            output_single = encoder(src_single)
        outputs_individual.append(output_single)
    for i in range(batch_size):
        diff = (output_batch[i] - outputs_individual[i][0]).abs().max().item()
        assert diff < 1e-05, f'Batch sample {i} differs from individual: {diff}'
    print(f'  ✓ Batch processing is independent')
    print()


def test_head_dimension_split():
    """Test that multi-head split is correct."""
    from solution import MultiHeadAttention
    print('Test 8: Multi-head dimension split')
    test_configs = [(64, 2), (128, 4), (256, 8), (512, 16)]
    for d_model, num_heads in test_configs:
        mha = MultiHeadAttention(d_model, num_heads, dropout=0.0)
        assert mha.d_k == d_model // num_heads
        assert mha.d_k * num_heads == d_model
        x = torch.randn(2, 5, d_model)
        with torch.no_grad():
            output = mha(x, x, x)
        assert output.shape == (2, 5, d_model)
    print(f'  ✓ All head configurations correct: {test_configs}')
    print()


def test_extreme_sequence_lengths():
    """Test with very short and very long sequences."""
    from solution import EncoderBlock, DecoderBlock, generate_causal_mask
    print('Test 9: Extreme sequence lengths')
    d_model = 128
    num_heads = 4
    d_ff = 512
    batch_size = 2
    encoder = EncoderBlock(d_model, num_heads, d_ff)
    decoder = DecoderBlock(d_model, num_heads, d_ff)
    encoder.eval()
    decoder.eval()
    test_cases = [(1, 1), (1, 50), (50, 1), (100, 100)]
    for src_len, tgt_len in test_cases:
        src = torch.randn(batch_size, src_len, d_model)
        tgt = torch.randn(batch_size, tgt_len, d_model)
        tgt_mask = generate_causal_mask(tgt_len)
        with torch.no_grad():
            memory = encoder(src)
            output = decoder(tgt, memory, tgt_mask)
        assert memory.shape == (batch_size, src_len, d_model)
        assert output.shape == (batch_size, tgt_len, d_model)
    print(f'  ✓ All extreme length cases passed: {test_cases}')
    print()


def test_numerical_stability():
    """Test numerical stability with extreme values."""
    from solution import EncoderBlock
    print('Test 10: Numerical stability')
    d_model = 256
    num_heads = 8
    d_ff = 1024
    batch_size = 2
    seq_len = 10
    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.0)
    encoder.eval()
    src_large = torch.randn(batch_size, seq_len, d_model) * 1000
    with torch.no_grad():
        output_large = encoder(src_large)
    assert not torch.isnan(output_large).any(), 'NaN with large inputs'
    assert not torch.isinf(output_large).any(), 'Inf with large inputs'
    src_small = torch.randn(batch_size, seq_len, d_model) * 1e-06
    with torch.no_grad():
        output_small = encoder(src_small)
    assert not torch.isnan(output_small).any(), 'NaN with small inputs'
    assert not torch.isinf(output_small).any(), 'Inf with small inputs'
    print(f'  ✓ Stable with large inputs (max: {output_large.abs().max():.2f})')
    print(f'  ✓ Stable with small inputs (max: {output_small.abs().max():.6f})')
    print()


def test_dropout_behavior():
    """Test dropout behavior in train vs eval mode."""
    from solution import EncoderBlock
    print('Test 11: Dropout behavior')
    d_model = 128
    num_heads = 4
    d_ff = 512
    batch_size = 2
    seq_len = 8
    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout=0.5)
    src = torch.randn(batch_size, seq_len, d_model)
    encoder.eval()
    with torch.no_grad():
        output1 = encoder(src)
        output2 = encoder(src)
    diff_eval = (output1 - output2).abs().max().item()
    assert diff_eval < 1e-07, 'Eval mode should be deterministic'
    encoder.train()
    torch.manual_seed(42)
    output1 = encoder(src)
    torch.manual_seed(43)
    output2 = encoder(src)
    diff_train = (output1 - output2).abs().max().item()
    assert diff_train > 0.001, 'Train mode should be stochastic'
    print(f'  ✓ Eval mode deterministic (diff: {diff_eval:.8f})')
    print(f'  ✓ Train mode stochastic (diff: {diff_train:.4f})')
    print()


def test_parameter_count():
    """Test that parameter count is reasonable."""
    from solution import EncoderBlock, DecoderBlock
    print('Test 12: Parameter count')
    d_model = 512
    num_heads = 8
    d_ff = 2048
    encoder = EncoderBlock(d_model, num_heads, d_ff)
    decoder = DecoderBlock(d_model, num_heads, d_ff)
    encoder_params = sum((p.numel() for p in encoder.parameters()))
    decoder_params = sum((p.numel() for p in decoder.parameters()))
    assert encoder_params > 1000000, 'Encoder should have > 1M params'
    assert decoder_params > 1000000, 'Decoder should have > 1M params'
    assert decoder_params > encoder_params, 'Decoder should have more params (2 attention layers vs 1)'
    print(f'  ✓ Encoder parameters: {encoder_params:,}')
    print(f'  ✓ Decoder parameters: {decoder_params:,}')
    print(f'  ✓ Decoder has more parameters than encoder (2 attention vs 1)')
    print()
