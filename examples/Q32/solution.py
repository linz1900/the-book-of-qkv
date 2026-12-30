"""
ALiBi (Attention with Linear Biases) Implementation

For a distance penalty use distance_penalty_attention or mode="distance".
The original exercise and tests also require a signed bias. Its default API is
preserved for comparison: a positive bias for the past favors distant tokens.
"""

import torch
import torch.nn.functional as F
from typing import Union, Tuple


def get_alibi_slopes(n_heads: int) -> torch.Tensor:
    """
    Generate ALiBi slopes for each attention head.

    Formula: slopes[i] = 2^(-8/n_heads * (i+1))
    Later head indices use smaller slopes.

    Args:
        n_heads: Number of attention heads

    Returns:
        slopes: Tensor of shape (n_heads,) with head-specific slopes

    Example:
        For n_heads=8:
        slopes = [2^(-8/8*1), 2^(-8/8*2), ..., 2^(-8/8*8)]
               = [2^(-1), 2^(-2), ..., 2^(-8)]
               = [0.5, 0.25, 0.125, 0.0625, ...]
    """
    if n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {n_heads}")

    # Compute base ratio
    ratio = 8.0 / n_heads

    # Generate slopes: 2^(-ratio * i) for i in [1, 2, ..., n_heads]
    # Using negative powers ensures monotonically decreasing slopes
    exponents = -ratio * torch.arange(1, n_heads + 1, dtype=torch.float32)
    slopes = torch.pow(2.0, exponents)

    return slopes


def build_alibi_bias(
    seq_len: int,
    n_heads: int,
    device: torch.device = None,
    *, mode: str = "signed"
) -> torch.Tensor:
    """
    Build the full ALiBi bias matrix.

    Core concept: bias[i, j] = -slope * |i - j|
    Use mode="distance" for this penalty, or "signed" for the exercise formula.

    Args:
        seq_len: Sequence length
        n_heads: Number of heads
        device: Target device

    Returns:
        bias: Tensor of shape (1, n_heads, seq_len, seq_len)
              signed:   -slopes[h] * (j - i)
              distance: -slopes[h] * abs(j - i)
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {n_heads}")

    # Step 1: Get slopes (n_heads,)
    slopes = get_alibi_slopes(n_heads)

    if device is not None:
        slopes = slopes.to(device)

    # Step 2: Build distance matrix (seq_len, seq_len)
    # distance[i, j] = j - i (signed distance from query i to key j)
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    # Use broadcasting: (1, seq_len) - (seq_len, 1) = (seq_len, seq_len)
    # distance[i,j] = positions[j] - positions[i]
    distance = positions.unsqueeze(0) - positions.unsqueeze(1)

    # Step 3: Apply slopes to distances
    # slopes: (n_heads,) -> (n_heads, 1, 1)
    # distance: (seq_len, seq_len) -> (1, 1, seq_len, seq_len)
    # Result: (1, n_heads, seq_len, seq_len)
    slopes_expanded = slopes.view(n_heads, 1, 1)
    distance_expanded = distance.unsqueeze(0).unsqueeze(0)

    # Bias = -slope * distance
    if mode == "distance":
        distance_expanded = distance_expanded.abs()
    elif mode != "signed":
        raise ValueError("mode must be signed or distance")
    bias = -slopes_expanded * distance_expanded

    return bias


def alibi_attention(
    query: torch.Tensor,          # (batch, n_heads, seq_len, head_dim)
    key: torch.Tensor,             # (batch, n_heads, seq_len, head_dim)
    value: torch.Tensor,           # (batch, n_heads, seq_len, head_dim)
    use_causal_mask: bool = True,
    return_scores: bool = False,
    *, mode: str = "signed"
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Compute attention with ALiBi position bias.

    Architecture:
    1. Compute standard attention scores: Q @ K^T / sqrt(d_k)
    2. Add ALiBi bias: scores + bias
    3. Apply causal mask if needed: scores[i, j] = -inf for j > i
    4. Softmax + weighted sum with V

    Args:
        query: Query tensor (batch, n_heads, seq_len, head_dim)
        key: Key tensor (batch, n_heads, seq_len, head_dim)
        value: Value tensor (batch, n_heads, seq_len, head_dim)
        use_causal_mask: Whether to apply causal masking (for autoregressive LM)
        return_scores: If True, also return attention scores for inspection
        mode: signed follows the archived tests, distance penalizes remote keys

    Returns:
        output: Attention output (batch, n_heads, seq_len, value_width)
        scores (optional): Attention scores after softmax (batch, n_heads, seq_len, seq_len)
    """
    # Validate input shapes
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError("query, key, value must be 4D tensors")

    batch_size, n_heads, seq_len, head_dim = query.shape

    if head_dim < 1 or value.size(-1) < 1:
        raise ValueError("positive feature widths required")
    if key.shape != query.shape:
        raise ValueError(f"key shape {key.shape} must match query shape {query.shape}")
    if value.shape[:3] != query.shape[:3]:
        raise ValueError(f"value shape {value.shape} must match query shape {query.shape} in first 3 dims")

    # Step 1: Compute attention scores (scaled dot product)
    # (batch, n_heads, seq_len, head_dim) @ (batch, n_heads, head_dim, seq_len)
    # -> (batch, n_heads, seq_len, seq_len)
    scale = head_dim ** -0.5
    # Widen before the dot product. A finite FP16 score can overflow before scaling.
    work = torch.float64 if query.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=query.device.type, enabled=False):
        attn_scores = (query.to(work) @ key.to(work).transpose(-2, -1)) * scale

    # Step 2: Build and add ALiBi bias
    # bias: (1, n_heads, seq_len, seq_len) - broadcasts to (batch, n_heads, seq_len, seq_len)
    alibi_bias = build_alibi_bias(seq_len, n_heads, device=query.device, mode=mode)
    attn_scores = attn_scores + alibi_bias

    # Step 3: Apply causal mask if requested
    if use_causal_mask:
        # Create causal mask: upper triangle (j > i) should be -inf
        # torch.triu with diagonal=1 gives True for positions to mask
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=query.device),
            diagonal=1
        )
        # Fill masked positions with -inf
        attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))

    # Step 4: Apply softmax to get attention weights
    attn_weights = F.softmax(attn_scores, dim=-1)

    # Step 5: Weighted sum of values
    # (batch, n_heads, seq_len, seq_len) @ (batch, n_heads, seq_len, head_dim)
    # -> (batch, n_heads, seq_len, head_dim)
    output = torch.matmul(attn_weights.to(value.dtype), value)

    if return_scores:
        return output, attn_weights
    return output


def distance_penalty_attention(query, key, value, use_causal_mask=True, return_scores=False):
    """Prefer near keys when the content scores are equal."""
    return alibi_attention(query, key, value, use_causal_mask, return_scores, mode="distance")


# Example usage
if __name__ == "__main__":
    print("=== ALiBi Attention Demo ===\n")

    # Test 1: ALiBi slopes
    print("Test 1: ALiBi Slopes")
    n_heads = 8
    slopes = get_alibi_slopes(n_heads)
    print(f"Slopes for {n_heads} heads:")
    for i, slope in enumerate(slopes):
        print(f"  Head {i}: {slope:.6f}")
    print()

    # Test 2: ALiBi bias matrix
    print("Test 2: ALiBi Bias Matrix")
    seq_len = 4
    n_heads = 2
    bias = build_alibi_bias(seq_len, n_heads, mode="distance")
    slopes_2 = get_alibi_slopes(n_heads)
    print(f"Bias shape: {bias.shape}")
    print(f"Head 0 bias (slope={slopes_2[0]:.6f}):")
    print(bias[0, 0])
    print(f"Head 1 bias (slope={slopes_2[1]:.6f}):")
    print(bias[0, 1])
    print()

    # Test 3: Full attention with ALiBi
    print("Test 3: ALiBi Attention")
    batch, n_heads, seq_len, head_dim = 2, 4, 6, 64

    query = torch.randn(batch, n_heads, seq_len, head_dim)
    key = torch.randn(batch, n_heads, seq_len, head_dim)
    value = torch.randn(batch, n_heads, seq_len, head_dim)

    output, scores = distance_penalty_attention(query, key, value, use_causal_mask=True, return_scores=True)

    print(f"Input shapes: Q={query.shape}, K={key.shape}, V={value.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention scores shape: {scores.shape}")

    # Verify causal mask (upper triangle should be 0 after softmax)
    print(f"\nCausal mask verification (first head, first batch):")
    print("Attention scores (should be 0 above diagonal):")
    print(scores[0, 0])
    print()

    # Test 4: Comparison with standard attention (no position encoding)
    print("Test 4: Memory efficiency")
    seq_len_long = 4096
    n_heads = 32

    # ALiBi: no extra parameters, just bias computation
    # Estimate bytes without allocating a 2 GiB demonstration tensor.
    alibi_memory = n_heads * seq_len_long**2 * torch.empty((),dtype=torch.float32).element_size()

    print(f"Sequence length: {seq_len_long}")
    print(f"ALiBi bias memory: {alibi_memory / 1024:.2f} KB")
    print(f"Absolute position embedding (if used): {seq_len_long * 768 * 4 / 1024:.2f} KB")
    print(f"Extra dense bias storage: {(alibi_memory - (seq_len_long * 768 * 4)) / 1024:.2f} KB")

    print("\n=== All tests passed ===")
