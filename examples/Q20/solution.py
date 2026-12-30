"""
Grouped-Query Attention Implementation

Core insight (Linus-style):
- Bad code: loops over heads, copies data, handles MHA/MQA/GQA separately
- Good code: one reshape + repeat_interleave, works for all cases
- Data structure drives everything: group_size = num_q_heads // num_kv_heads
"""

import torch
import torch.nn.functional as F


def grouped_query_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Grouped-Query Attention (GQA) implementation.

    Args:
        q: Query tensor [batch, seq_len, num_q_heads, head_dim]
        k: Key tensor [batch, seq_len, num_kv_heads, head_dim]
        v: Value tensor [batch, seq_len, num_kv_heads, head_dim]
        num_q_heads: Number of query heads
        num_kv_heads: Number of key/value heads (must divide num_q_heads)
        causal: Whether to apply causal masking

    Returns:
        Attention output [batch, seq_len, num_q_heads, head_dim]

    Raises:
        ValueError: If num_q_heads not divisible by num_kv_heads
        ValueError: If tensor shapes don't match expected dimensions
    """
    # Linus principle: "Fail fast, fail loud"
    if any(type(n) is not int or n <= 0 for n in (num_q_heads, num_kv_heads)):
        raise ValueError("head counts must be positive integers")
    if q.ndim != 4 or q.size(-1) <= 0:
        raise ValueError("rank-four queries with positive head width required")
    if not q.is_floating_point() or any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("matching devices and floating dtypes required")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by "
            f"num_kv_heads ({num_kv_heads})"
        )

    batch, seq_len, q_heads, head_dim = q.shape

    # Validate shapes
    if k.shape != (batch, seq_len, num_kv_heads, head_dim):
        raise ValueError(f"Expected k shape {(batch, seq_len, num_kv_heads, head_dim)}, got {k.shape}")
    if v.shape != (batch, seq_len, num_kv_heads, head_dim):
        raise ValueError(f"Expected v shape {(batch, seq_len, num_kv_heads, head_dim)}, got {v.shape}")
    if q_heads != num_q_heads:
        raise ValueError(f"q has {q_heads} heads but num_q_heads={num_q_heads}")

    # Core GQA logic: expand KV heads to match Q heads
    # Each KV head serves group_size Q heads
    group_size = num_q_heads // num_kv_heads

    # Expand KV heads: [batch, seq_len, num_kv_heads, head_dim]
    #               -> [batch, seq_len, num_q_heads, head_dim]
    # repeat_interleave ensures correct grouping:
    # If num_kv_heads=2, num_q_heads=8, group_size=4:
    # KV head 0 -> Q heads [0,1,2,3]
    # KV head 1 -> Q heads [4,5,6,7]
    k_expanded = k.repeat_interleave(group_size, dim=2)  # dim=2 is the head dimension
    v_expanded = v.repeat_interleave(group_size, dim=2)

    # Standard scaled dot-product attention
    # Reshape for batch matrix multiply: [batch * num_q_heads, seq_len, head_dim]
    batch_heads = batch * num_q_heads
    q_reshaped = q.transpose(1, 2).reshape(batch_heads, seq_len, head_dim)
    k_reshaped = k_expanded.transpose(1, 2).reshape(batch_heads, seq_len, head_dim)
    v_reshaped = v_expanded.transpose(1, 2).reshape(batch_heads, seq_len, head_dim)

    # Compute attention scores: Q @ K^T / sqrt(d_k)
    # [batch * num_q_heads, seq_len, seq_len]
    scale = head_dim ** -0.5
    # Disable autocast for both products. Half-precision 300 * 300
    # exceeds the largest finite FP16 score even at head width one.
    with torch.autocast(device_type=q.device.type, enabled=False):
        if q.dtype in (torch.float16, torch.bfloat16):
            q_reshaped, k_reshaped = q_reshaped.float(), k_reshaped.float()
        attn_scores = torch.bmm(q_reshaped, k_reshaped.transpose(1, 2)) * scale

    # Apply causal mask if requested
    if causal:
        # Create causal mask: upper triangular part set to -inf
        mask = torch.triu(
            torch.full((seq_len, seq_len), float('-inf'), device=q.device, dtype=attn_scores.dtype),
            diagonal=1
        )
        attn_scores = attn_scores + mask

    # Softmax to get attention weights
    attn_weights = F.softmax(attn_scores, dim=-1)

    # Apply attention to values: attn_weights @ V
    # [batch * num_q_heads, seq_len, head_dim]
    with torch.autocast(device_type=q.device.type, enabled=False):
        output = torch.bmm(attn_weights, v_reshaped.to(attn_weights.dtype)).to(v.dtype)

    # Reshape back to [batch, seq_len, num_q_heads, head_dim]
    output = output.reshape(batch, num_q_heads, seq_len, head_dim).transpose(1, 2)

    return output


def grouped_query_attention_optimized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Memory-optimized GQA using PyTorch 2.0's scaled_dot_product_attention.

    This version uses Flash Attention when available, providing better performance
    and lower memory usage for long sequences.

    Same interface as grouped_query_attention().
    """
    if any(type(n) is not int or n <= 0 for n in (num_q_heads, num_kv_heads)):
        raise ValueError("head counts must be positive integers")
    if q.ndim != 4 or q.size(-1) <= 0:
        raise ValueError("rank-four queries with positive head width required")
    if not q.is_floating_point() or any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("matching devices and floating dtypes required")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by "
            f"num_kv_heads ({num_kv_heads})"
        )

    batch, seq_len, q_heads, head_dim = q.shape

    if k.shape != (batch, seq_len, num_kv_heads, head_dim):
        raise ValueError(f"Expected k shape {(batch, seq_len, num_kv_heads, head_dim)}, got {k.shape}")
    if v.shape != (batch, seq_len, num_kv_heads, head_dim):
        raise ValueError(f"Expected v shape {(batch, seq_len, num_kv_heads, head_dim)}, got {v.shape}")
    if q_heads != num_q_heads:
        raise ValueError(f"q has {q_heads} heads but num_q_heads={num_q_heads}")

    group_size = num_q_heads // num_kv_heads

    # Expand KV to match Q heads
    k_expanded = k.repeat_interleave(group_size, dim=2)
    v_expanded = v.repeat_interleave(group_size, dim=2)

    # Transpose to [batch, num_heads, seq_len, head_dim] for SDPA
    q_t = q.transpose(1, 2)  # [batch, num_q_heads, seq_len, head_dim]
    k_t = k_expanded.transpose(1, 2)
    v_t = v_expanded.transpose(1, 2)

    # Use PyTorch's optimized SDPA (uses Flash Attention if available)
    output = F.scaled_dot_product_attention(
        q_t, k_t, v_t,
        is_causal=causal,
        dropout_p=0.0,
    )

    # Transpose back to [batch, seq_len, num_q_heads, head_dim]
    output = output.transpose(1, 2)

    return output


# Export both versions
__all__ = ['grouped_query_attention', 'grouped_query_attention_optimized']
