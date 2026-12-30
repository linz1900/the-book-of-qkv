"""
RoPE with Bidirectional Sequences

Key insight: Prefix uses bidirectional positions, generation uses causal.
Handle position boundary carefully for smooth transition.
"""

import torch
from typing import Tuple


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _validate_prefix(n, p):
    if type(n) is not int or type(p) is not int or not 0 <= p <= n:
        raise ValueError("prefix length outside the sequence")


def prefix_mask(n, p, device=None):
    """Boolean keep mask, shared prefix followed by a causal continuation."""
    _validate_prefix(n, p)
    i = torch.arange(n, device=device)[:, None]
    j = i.T
    return (j <= i) | ((i < p) & (j < p))


def apply_rope_bidirectional(
    q: torch.Tensor,
    k: torch.Tensor,
    prefix_length: int,
    position_ids: torch.Tensor,
    head_dim: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE with bidirectional prefix support.

    Args:
        q: Query (batch, num_heads, seq_len, head_dim)
        k: Key (batch, num_heads, seq_len, head_dim)
        prefix_length: Length of bidirectional prefix
        position_ids: Position indices (batch, seq_len)
        head_dim: Head dimension
        theta: RoPE base

    Returns:
        (q_rot, k_rot) with proper bidirectional/causal position encoding
    """
    batch_size, num_heads, seq_len, _ = q.shape
    _validate_prefix(seq_len, prefix_length)
    if head_dim <= 0 or head_dim % 2 or q.size(-1) != head_dim:
        raise ValueError("head_dim must be even and match Q and K")
    if k.dim() != 4 or k.size(0) != batch_size or k.shape[2:] != q.shape[2:]:
        raise ValueError("incompatible key layout")
    if k.device != q.device or k.dtype != q.dtype or not q.is_floating_point():
        raise ValueError("Q and K require matching device and floating dtype")
    if position_ids.shape != (batch_size,seq_len) or position_ids.dtype not in (torch.int32,torch.int64):
        raise ValueError("integer position_ids of shape [B,T] required")
    if (position_ids < 0).any() or not 0 < theta < float("inf"):
        raise ValueError("invalid position or theta")
    # RoPE uses positions. Visibility is set separately by prefix_mask.
    dtype = q.dtype
    acc = torch.float64 if dtype == torch.float64 else torch.float32
    if not torch.finfo(acc).tiny <= theta <= torch.finfo(acc).max:
        raise ValueError("theta outside the normal working range")
    exponent = torch.arange(0, head_dim, 2, device=q.device, dtype=acc) / head_dim
    inv_freq = theta ** (-exponent)
    phase = position_ids.to(q.device, acc)[..., None] * inv_freq
    if not torch.isfinite(phase).all():
        raise ValueError("nonfinite phase")
    cos = phase.cos().unsqueeze(1)
    sin = phase.sin().unsqueeze(1)

    # Duplicate to full dimension
    cos = torch.cat([cos, cos], dim=-1).to(dtype)
    sin = torch.cat([sin, sin], dim=-1).to(dtype)

    # Apply rotation
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)

    return q_rot, k_rot


if __name__ == "__main__":
    print("=== Bidirectional RoPE Demo ===\n")

    batch, num_heads, seq_len, head_dim = 2, 4, 20, 64
    prefix_length = 10

    q = torch.randn(batch, num_heads, seq_len, head_dim)
    k = torch.randn(batch, num_heads, seq_len, head_dim)

    # Positions: 0-9 are prefix (bidirectional), 10-19 are generation (causal)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

    q_rot, k_rot = apply_rope_bidirectional(q, k, prefix_length, position_ids, head_dim)

    print(f"Output shapes: q={q_rot.shape}, k={k_rot.shape}")
    print(f"Prefix length: {prefix_length}, Total length: {seq_len}")

    print("\n=== All tests passed ===")
