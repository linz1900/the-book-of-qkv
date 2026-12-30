"""Tests adapted for pytest from Q19, eval_script_private.py.
JonnesLin / mle-leetcode · © 2026 MLE-Leetcode Contributors.
https://github.com/JonnesLin/mle-leetcode/tree/490385044b103e4dd599150183e14b05d00c9ab3
CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/
Merged for local use, omitting standalone runners and superseded cases.
Test outcomes use assertions instead of returned metrics.
"""

import os
import pytest


# eval_script_private.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from solution import MultiQueryAttention
import math


def test_kv_no_duplication():
    """
    Private Test 1: Verify K/V are NOT duplicated internally.

    Critical: Bad implementations copy K/V to match num_heads, defeating MQA's purpose.
    We verify by checking intermediate tensor shapes during forward pass.
    """
    batch_size, seq_len, embed_dim = (2, 4, 64)
    num_heads = 8
    head_dim = embed_dim // num_heads
    mqa = MultiQueryAttention(embed_dim, num_heads)
    x = torch.randn(batch_size, seq_len, embed_dim)
    k_shape = None
    v_shape = None

    def k_hook(module, input, output):
        nonlocal k_shape
        k_shape = output.shape

    def v_hook(module, input, output):
        nonlocal v_shape
        v_shape = output.shape
    k_handle = mqa.k_proj.register_forward_hook(k_hook)
    v_handle = mqa.v_proj.register_forward_hook(v_hook)
    _ = mqa(x)
    k_handle.remove()
    v_handle.remove()
    assert k_shape == (batch_size, seq_len, head_dim), f'K projection output should be (B, L, head_dim), got {k_shape}'
    assert v_shape == (batch_size, seq_len, head_dim), f'V projection output should be (B, L, head_dim), got {v_shape}'
    print('✓ Private Test 1 passed: K/V not duplicated')


def test_broadcasting_correctness():
    """
    Private Test 2: Verify broadcasting works correctly for attention computation.

    The attention scores should be computed by broadcasting (B, num_heads, L, head_dim)
    with (B, 1, L, head_dim), not by repeating K/V.
    """
    batch_size, seq_len, embed_dim = (1, 3, 48)
    num_heads = 4
    head_dim = embed_dim // num_heads
    torch.manual_seed(42)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()
    x = torch.randn(batch_size, seq_len, embed_dim)
    with torch.no_grad():
        output = mqa(x)
    with torch.no_grad():
        q = mqa.q_proj(x)
        k = mqa.k_proj(x)
        v = mqa.v_proj(x)
        q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, 1, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, 1, head_dim).transpose(1, 2)
        scale = math.sqrt(head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, embed_dim)
        expected_output = mqa.out_proj(attn_output)
    assert torch.allclose(output, expected_output, atol=1e-05), "Output doesn't match expected broadcast-based computation"
    print('✓ Private Test 2 passed: Broadcasting correctness')


def test_attention_weights_shared_kv():
    """
    Private Test 3: Verify all query heads use the same K/V.

    Since K/V are shared, different query heads should have attention patterns
    that differ only by the query projection, not by different K/V values.
    """
    batch_size, seq_len, embed_dim = (1, 4, 32)
    num_heads = 4
    torch.manual_seed(99)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()
    x = torch.randn(batch_size, seq_len, embed_dim)
    attention_scores = []
    with torch.no_grad():
        q = mqa.q_proj(x)
        k = mqa.k_proj(x)
        q = q.view(batch_size, seq_len, num_heads, mqa.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, 1, mqa.head_dim).transpose(1, 2)
        scale = math.sqrt(mqa.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        for h in range(num_heads):
            attention_scores.append(scores[0, h, :, :])
    assert k.shape[1] == 1, 'K should have only 1 head dimension'
    print('✓ Private Test 3 passed: Attention weights use shared K/V')


def test_causal_mask_correctness():
    """
    Private Test 4: Verify causal masking prevents information leakage.

    With causal mask, position i should only depend on positions <= i.
    """
    batch_size, seq_len, embed_dim = (1, 5, 32)
    num_heads = 4
    torch.manual_seed(77)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()
    x = torch.zeros(batch_size, seq_len, embed_dim)
    for i in range(seq_len):
        x[0, i, :] = i + 1
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    with torch.no_grad():
        output = mqa(x, mask)
    x_modified = x.clone()
    x_modified[0, -1, :] = 999.0
    with torch.no_grad():
        output_modified = mqa(x_modified, mask)
    for i in range(seq_len - 1):
        assert torch.allclose(output[0, i, :], output_modified[0, i, :], atol=1e-05), f'Position {i} changed when future position was modified (information leakage!)'
    print('✓ Private Test 4 passed: Causal mask prevents information leakage')


def test_numerical_stability():
    """
    Private Test 5: Verify numerical stability with extreme values.

    Attention should handle large logits without producing NaN/Inf.
    """
    batch_size, seq_len, embed_dim = (2, 8, 64)
    num_heads = 8
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()
    x_large = torch.randn(batch_size, seq_len, embed_dim) * 100
    with torch.no_grad():
        output = mqa(x_large)
    assert not torch.isnan(output).any(), 'Output contains NaN with large inputs'
    assert not torch.isinf(output).any(), 'Output contains Inf with large inputs'
    x_small = torch.randn(batch_size, seq_len, embed_dim) * 1e-06
    with torch.no_grad():
        output = mqa(x_small)
    assert not torch.isnan(output).any(), 'Output contains NaN with small inputs'
    assert not torch.isinf(output).any(), 'Output contains Inf with small inputs'
    print('✓ Private Test 5 passed: Numerical stability')


def test_scaling_factor():
    """
    Private Test 6: Verify correct attention scaling by sqrt(d_k).

    Without proper scaling, softmax can saturate with large d_k.
    """
    batch_size, seq_len = (1, 4)
    for embed_dim, num_heads in [(32, 4), (128, 8), (512, 16)]:
        head_dim = embed_dim // num_heads
        torch.manual_seed(42)
        mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
        mqa.eval()
        x = torch.randn(batch_size, seq_len, embed_dim)
        with torch.no_grad():
            q = mqa.q_proj(x)
            k = mqa.k_proj(x)
            q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, 1, head_dim).transpose(1, 2)
            unscaled_scores = torch.matmul(q, k.transpose(-2, -1))
            scaled_scores = unscaled_scores / math.sqrt(head_dim)
            variance = scaled_scores.var().item()
            assert variance < 100, f'Attention scores variance too large: {variance}'
    print('✓ Private Test 6 passed: Correct scaling factor')


def test_mask_infinity_handling():
    """
    Private Test 7: Verify masked positions get -inf before softmax.

    Ensures masked attention weights are exactly 0 after softmax.
    """
    batch_size, seq_len, embed_dim = (1, 4, 32)
    num_heads = 4
    torch.manual_seed(55)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()
    x = torch.randn(batch_size, seq_len, embed_dim)
    mask = torch.zeros(batch_size, seq_len, seq_len, dtype=torch.bool)
    mask[:, :, -1] = True
    weights_captured = []

    def attention_hook(scores):
        weights_captured.append(F.softmax(scores, dim=-1))
        return scores
    with torch.no_grad():
        q = mqa.q_proj(x)
        k = mqa.k_proj(x)
        v = mqa.v_proj(x)
        q = q.view(batch_size, seq_len, num_heads, mqa.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, 1, mqa.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(mqa.head_dim)
        mask_expanded = mask.unsqueeze(1)
        scores_masked = scores.masked_fill(mask_expanded, float('-inf'))
        weights = F.softmax(scores_masked, dim=-1)
        assert torch.allclose(weights[:, :, :, -1], torch.zeros_like(weights[:, :, :, -1]), atol=1e-06), 'Masked positions should have attention weight 0'
    print('✓ Private Test 7 passed: Mask infinity handling')


def test_parameter_count():
    """
    Private Test 8: Verify exact parameter count reduction vs MHA.

    MQA should have fewer parameters due to single K/V heads.
    """
    embed_dim = 512
    num_heads = 16
    head_dim = embed_dim // num_heads
    mqa = MultiQueryAttention(embed_dim, num_heads)
    q_params = mqa.q_proj.weight.numel()
    k_params = mqa.k_proj.weight.numel()
    v_params = mqa.v_proj.weight.numel()
    out_params = mqa.out_proj.weight.numel()
    total_params = q_params + k_params + v_params + out_params
    expected_q = embed_dim * embed_dim
    expected_k = head_dim * embed_dim
    expected_v = head_dim * embed_dim
    expected_out = embed_dim * embed_dim
    assert q_params == expected_q, f'Q params: expected {expected_q}, got {q_params}'
    assert k_params == expected_k, f'K params: expected {expected_k}, got {k_params}'
    assert v_params == expected_v, f'V params: expected {expected_v}, got {v_params}'
    mha_qkv_params = 3 * embed_dim * embed_dim
    mqa_qkv_params = q_params + k_params + v_params
    reduction = (mha_qkv_params - mqa_qkv_params) / mha_qkv_params
    expected_reduction = (num_heads - 1) / (num_heads * 1.5)
    assert reduction > 0.4, f'Parameter reduction too small: {reduction * 100:.1f}%'
    print(f'✓ Private Test 8 passed: Parameter count ({reduction * 100:.1f}% reduction vs MHA)')


def test_batch_independence():
    """
    Private Test 9: Verify batch samples are processed independently.

    Output for batch[i] should not depend on batch[j].
    """
    seq_len, embed_dim = (6, 64)
    num_heads = 8
    torch.manual_seed(33)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.0)
    mqa.eval()
    x_batch = torch.randn(4, seq_len, embed_dim)
    with torch.no_grad():
        output_batch = mqa(x_batch)
        outputs_individual = []
        for i in range(4):
            out = mqa(x_batch[i:i + 1])
            outputs_individual.append(out)
        output_concat = torch.cat(outputs_individual, dim=0)
    assert torch.allclose(output_batch, output_concat, atol=1e-05), 'Batch processing should be equivalent to individual processing'
    print('✓ Private Test 9 passed: Batch independence')


def test_dropout_training_vs_eval():
    """
    Private Test 10: Verify dropout behaves differently in train vs eval mode.
    """
    batch_size, seq_len, embed_dim = (2, 5, 32)
    num_heads = 4
    torch.manual_seed(11)
    mqa = MultiQueryAttention(embed_dim, num_heads, dropout=0.5)
    x = torch.randn(batch_size, seq_len, embed_dim)
    mqa.train()
    with torch.no_grad():
        out1_train = mqa(x)
        out2_train = mqa(x)
    assert not torch.allclose(out1_train, out2_train, atol=1e-05), 'Dropout should cause different outputs in training mode'
    mqa.eval()
    with torch.no_grad():
        out1_eval = mqa(x)
        out2_eval = mqa(x)
    assert torch.allclose(out1_eval, out2_eval, atol=1e-06), 'Outputs should be deterministic in eval mode'
    print('✓ Private Test 10 passed: Dropout training vs eval')
