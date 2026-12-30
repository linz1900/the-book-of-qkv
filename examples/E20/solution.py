"""
Multi-Query Attention (MQA) Implementation

Core principle: K/V have 1 head, Q has multiple heads, broadcasting handles the rest.
No special cases, no duplication - just clean data structures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


def _scores_fp32(query, key):
    """Upcast half-precision inputs before multiplication to avoid score overflow."""
    if query.dtype in (torch.float16, torch.bfloat16):
        with torch.autocast(device_type=query.device.type, enabled=False):
            return query.float() @ key.float().transpose(-2, -1)
    return query @ key.transpose(-2, -1)


class MultiQueryAttention(nn.Module):
    """
    Multi-Query Attention: Multiple Q heads share single K/V heads.

    Key insight: This is NOT "copy K/V to match Q heads" - that defeats the purpose.
    Instead, use broadcasting: (B, num_heads, L, D) @ (B, 1, L, D) works naturally.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        """
        Args:
            embed_dim: Total embedding dimension (must be divisible by num_heads)
            num_heads: Number of query heads (K/V always have 1 head)
            dropout: Dropout probability for attention weights
        """
        super().__init__()

        if any(type(v) is not int or v <= 0 for v in (embed_dim, num_heads)):
            raise ValueError("positive integer dimensions required")
        if not 0 <= dropout <= 1:
            raise ValueError("dropout must lie in [0, 1]")
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        # Q: projects to full embed_dim (split into num_heads later)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # K, V: project to SINGLE head only (head_dim, not embed_dim)
        # This is the core of MQA - no per-head K/V
        self.k_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, self.head_dim, bias=False)

        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Scaling factor for numerical stability
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, embed_dim)
            mask: Optional mask (batch_size, seq_len, seq_len) or (batch_size, 1, seq_len, seq_len)
                  True values are MASKED OUT (set to -inf before softmax)

        Returns:
            Output tensor (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape

        # Project to Q, K, V
        # Q: (B, L, embed_dim) - will split into heads
        # K, V: (B, L, head_dim) - single head only
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape Q into multiple heads: (B, L, num_heads, head_dim) -> (B, num_heads, L, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Reshape K, V to add head dimension: (B, L, head_dim) -> (B, 1, L, head_dim)
        # The "1" here is critical - it broadcasts to num_heads automatically
        k = k.view(batch_size, seq_len, 1, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, 1, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        # Q: (B, num_heads, L, head_dim)
        # K: (B, 1, L, head_dim) - broadcasts to (B, num_heads, L, head_dim)
        # attn_scores: (B, num_heads, L, L)
        attn_scores = _scores_fp32(q, k) / self.scale

        # Apply mask if provided
        if mask is not None:
            # Ensure mask has correct shape for broadcasting
            if mask.dim() == 3:
                # (B, L, L) -> (B, 1, L, L)
                mask = mask.unsqueeze(1)
            # mask shape: (B, 1, L, L) or (B, num_heads, L, L)
            # True positions are masked (set to -inf)
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))

        # Softmax over last dimension (keys)
        # An empty row must also have finite backward values.
        blocked = torch.isneginf(attn_scores).all(dim=-1, keepdim=True)
        safe_scores = attn_scores.masked_fill(blocked, 0.0)
        attn_weights = F.softmax(safe_scores, dim=-1).masked_fill(blocked, 0.0)

        # Apply dropout
        if self.dropout > 0.0:
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        # Apply attention to values
        # attn_weights: (B, num_heads, L, L)
        # V: (B, 1, L, head_dim) - broadcasts to (B, num_heads, L, head_dim)
        # attn_output: (B, num_heads, L, head_dim)
        attn_output = torch.matmul(attn_weights.to(v.dtype), v)

        # Reshape back: (B, num_heads, L, head_dim) -> (B, L, num_heads, head_dim) -> (B, L, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)

        # Final output projection
        output = self.out_proj(attn_output)

        return output


def verify_kv_sharing():
    """
    Verification that K/V are indeed single-head (not duplicated).
    This is the whole point of MQA - memory efficiency.
    """
    embed_dim = 128
    num_heads = 8
    head_dim = embed_dim // num_heads  # 16

    mqa = MultiQueryAttention(embed_dim, num_heads)

    # Check projection layer dimensions
    assert mqa.q_proj.weight.shape == (embed_dim, embed_dim), "Q should project to full embed_dim"
    assert mqa.k_proj.weight.shape == (head_dim, embed_dim), "K should project to single head_dim"
    assert mqa.v_proj.weight.shape == (head_dim, embed_dim), "V should project to single head_dim"

    # Check parameter count difference vs MHA
    # MHA would have: 3 * embed_dim * embed_dim parameters for Q, K, V
    # MQA has: embed_dim * embed_dim (Q) + 2 * head_dim * embed_dim (K, V)
    mqa_params = embed_dim * embed_dim + 2 * head_dim * embed_dim
    mha_params = 3 * embed_dim * embed_dim

    savings = (mha_params - mqa_params) / mha_params
    print(f"Parameter savings: {savings * 100:.1f}%")
    print(f"MQA QKV params: {mqa_params:,}")
    print(f"MHA QKV params: {mha_params:,}")

    return True


if __name__ == "__main__":
    # Basic functionality test
    batch_size, seq_len, embed_dim = 2, 4, 128
    num_heads = 8

    mqa = MultiQueryAttention(embed_dim, num_heads)
    x = torch.randn(batch_size, seq_len, embed_dim)

    # Test 1: Basic forward pass
    output = mqa(x)
    assert output.shape == (batch_size, seq_len, embed_dim), "Output shape mismatch"
    print(f"✓ Basic forward pass: {output.shape}")

    # Test 2: With causal mask
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    output_masked = mqa(x, mask)
    assert output_masked.shape == (batch_size, seq_len, embed_dim), "Masked output shape mismatch"
    print(f"✓ Causal masking: {output_masked.shape}")

    # Test 3: Verify K/V sharing
    verify_kv_sharing()
    print("✓ K/V sharing verified")

    print("\n=== All tests passed ===")
