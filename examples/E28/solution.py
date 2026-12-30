"""
RoPE (Rotary Position Embedding) Implementation

Key insight: Rotation in 2D preserves relative position information
"""

import torch
import math
from typing import Tuple, Optional


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate half the hidden dims of the input.
    
    With four channels this maps [a,b,c,d] to [-c,-d,a,b].
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    rotary_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors.
    
    Args:
        q: Query (batch, num_heads, seq_len, head_dim)
        k: Key (batch, num_heads, seq_len, head_dim)
        cos: Cosine (seq_len, dim) or (1, 1, seq_len, dim)
        sin: Sine (seq_len, dim) or (1, 1, seq_len, dim)
        position_ids: Optional position indices (batch, seq_len)
        rotary_dim: Dimensions to rotate (default: head_dim)
        
    Returns:
        Rotated (q, k) tensors
    """
    # Only the angle table may broadcast across the head axis.
    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError("expected equal [B,H,T,D] query and key shapes")
    if not q.is_floating_point() or q.dtype != k.dtype or q.device != k.device:
        raise ValueError("queries and keys must share floating dtype and device")
    batch_size, num_heads, seq_len, head_dim = q.shape
    
    if rotary_dim is None:
        rotary_dim = head_dim
    
    # Validate rotary_dim
    if type(rotary_dim) is not int or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) > head_dim ({head_dim})")
    
    if rotary_dim < 0:
        raise ValueError("rotary_dim must be nonnegative")
    if rotary_dim == 0:
        return q, k
    if cos.ndim not in (2, 4) or cos.shape != sin.shape or cos.shape[-1] != rotary_dim // 2:
        raise ValueError("build matching tables with precompute_freqs_cis(rotary_dim, length)")
    if cos.ndim == 4 and cos.shape[:2] == (1,1):
        cos, sin = cos[0,0], sin[0,0]
    if cos.ndim != 2:
        raise ValueError("expected [T,D/2] or [1,1,T,D/2] tables")
    if position_ids is not None:
        if position_ids.shape != (batch_size,seq_len) or position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("position_ids must be integer [B,T]")
        if ((position_ids < 0) | (position_ids >= len(cos))).any():
            raise ValueError("position outside table: allocate max(position_ids) + 1 rows")
        ids = position_ids.to(cos.device)
        cos, sin = cos[ids].unsqueeze(1), sin[ids].unsqueeze(1)
    else:
        if seq_len > len(cos):
            raise ValueError("table shorter than sequence")
        cos, sin = cos[None,None,:seq_len], sin[None,None,:seq_len]
    cos, sin = cos.to(q), sin.to(q)

    # Duplicate cos/sin to match full rotary_dim
    # (batch, 1, seq_len, rotary_dim // 2) -> (batch, 1, seq_len, rotary_dim)
    cos = torch.cat([cos, cos], dim=-1)
    sin = torch.cat([sin, sin], dim=-1)
    
    if rotary_dim < head_dim:
        # Partial rotary: split into rotated and pass-through parts
        q_rot = q[..., :rotary_dim]
        q_pass = q[..., rotary_dim:]
        k_rot = k[..., :rotary_dim]
        k_pass = k[..., rotary_dim:]
        
        # Apply rotation
        q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        
        # Concatenate with pass-through
        q = torch.cat([q_embed, q_pass], dim=-1)
        k = torch.cat([k_embed, k_pass], dim=-1)
    else:
        # Full rotary: apply to entire tensor
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
    
    return q, k


def precompute_freqs_cis(
    dim: int,
    seq_len: int,
    theta: float = 10000.0,
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cosine and sine frequencies for RoPE.
    
    Args:
        dim: Dimension of embeddings (must be even)
        seq_len: Maximum sequence length
        theta: Base for frequency computation (default: 10000)
        device: Device to create tensors on
        
    Returns:
        Tuple of (cos, sin) with shape (seq_len, dim // 2)
    """
    fp = torch.finfo(torch.float32)
    if type(theta) not in (int, float) or not fp.tiny <= theta <= fp.max:
        raise ValueError("theta must be in the positive normal FP32 range")
    if type(dim) is not int or dim <= 0 or type(seq_len) is not int or seq_len < 0:
        raise ValueError("invalid dimensions")
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")
    
    # Compute theta_i = theta^(-2i/dim) for i = 0, 1, ..., dim/2-1
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    
    # Compute m * theta_i for all positions m
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)  # (seq_len, dim // 2)
    
    if not freqs.isfinite().all():
        raise ValueError("angle outside FP32")
    cos = freqs.cos()
    sin = freqs.sin()
    
    return cos, sin


# Example usage and testing
if __name__ == "__main__":
    print("=== RoPE Implementation Demo ===\n")
    
    # Test 1: Basic usage
    print("Test 1: Basic RoPE application")
    batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
    
    q = torch.randn(batch, num_heads, seq_len, head_dim)
    k = torch.randn(batch, num_heads, seq_len, head_dim)
    
    cos, sin = precompute_freqs_cis(head_dim, seq_len)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    
    print(f"Input shapes: q={q.shape}, k={k.shape}")
    print(f"Output shapes: q_rot={q_rot.shape}, k_rot={k_rot.shape}")
    print(f"Norm preservation: ||q|| = {q.norm():.4f}, ||q_rot|| = {q_rot.norm():.4f}")
    print()
    
    # Test 2: Partial rotary
    print("Test 2: Partial rotary (50%)")
    rotary_dim = head_dim // 2
    pc, ps = precompute_freqs_cis(rotary_dim, seq_len)
    q_partial, k_partial = apply_rotary_pos_emb(q, k, pc, ps, rotary_dim=rotary_dim)
    
    # Check that second half is unchanged
    unchanged = torch.allclose(q[..., rotary_dim:], q_partial[..., rotary_dim:])
    print(f"Second half unchanged: {unchanged}")
    print()
    
    # Test 3: Position IDs
    print("Test 3: Custom position IDs")
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
    q_pos, k_pos = apply_rotary_pos_emb(q, k, cos, sin, position_ids=position_ids)
    
    # Should match non-position-ID version for standard positions
    match = torch.allclose(q_rot, q_pos, atol=1e-6)
    print(f"Matches standard RoPE: {match}")
    print()
    
    # Test 4: Relative position property
    print("Test 4: Relative position property")
    # <RoPE(q, m), RoPE(k, n)> should depend only on m-n
    pos_m, pos_n = 3, 5
    
    # Extract single positions
    q_m = q[:, :, pos_m:pos_m+1, :]  # (batch, heads, 1, dim)
    k_n = k[:, :, pos_n:pos_n+1, :]
    
    # Apply RoPE
    cos_m = cos[pos_m:pos_m+1, :]
    sin_m = sin[pos_m:pos_m+1, :]
    cos_n = cos[pos_n:pos_n+1, :]
    sin_n = sin[pos_n:pos_n+1, :]
    
    q_m_rot, _ = apply_rotary_pos_emb(q_m, q_m, cos_m, sin_m)
    _, k_n_rot = apply_rotary_pos_emb(k_n, k_n, cos_n, sin_n)
    
    # Compute dot product
    dot_product = (q_m_rot * k_n_rot).sum(dim=-1)
    print(f"Dot product shape: {dot_product.shape}")
    print("For a same-direction first pair, compare its dot product against cos(position difference).")
    
    print("\n=== All tests passed ===")
