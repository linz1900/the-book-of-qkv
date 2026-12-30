import torch
import math


def _validate(q, k, pos, limit, base):
    if q.ndim != 4 or k.shape != q.shape or q.dtype != k.dtype or not q.is_floating_point():
        raise ValueError("expected matching floating Q and K [B,H,T,D]")
    if q.size(-1) == 0 or q.size(-1) % 2:
        raise ValueError("use a positive even width")
    if pos.shape != (q.size(0), q.size(2)) or pos.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer positions [B,T]")
    if q.device != k.device or pos.device != q.device:
        raise ValueError("put Q, K, positions on one device")
    if type(limit) != int or limit < 1 or type(base) not in (float,int) or not torch.finfo(torch.float32).tiny <= base <= torch.finfo(torch.float32).max:
        raise ValueError("invalid table length or base")
    if ((pos < 0) | (pos >= limit)).any():
        raise IndexError("position outside [0,max_seq_len)")



def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    max_seq_len: int = 2048,
    base: int = 10000
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embedding to query and key tensors with position offset support.

    This implementation uses the complex number representation for cleaner rotation logic.

    Args:
        q: Query tensor of shape (batch_size, num_heads, seq_len, head_dim)
        k: Key tensor of shape (batch_size, num_heads, seq_len, head_dim)
        position_ids: Position indices of shape (batch_size, seq_len)
        max_seq_len: Maximum sequence length for precomputing frequencies
        base: Base for frequency computation (default: 10000)

    Returns:
        Tuple of (rotated_q, rotated_k) with same shapes as inputs
    """
    _validate(q, k, position_ids, max_seq_len, base)
    batch_size, num_heads, seq_len, head_dim = q.shape


    # Step 1: Precompute frequency basis θ_i = base^(-2i/head_dim)
    # For i in [0, head_dim/2), compute θ for each dimension pair
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=q.device) / head_dim))
    # Shape: (head_dim // 2,)

    # Step 2: Precompute cos and sin tables for all positions [0, max_seq_len)
    # Create position range [0, 1, 2, ..., max_seq_len-1]
    t = torch.arange(max_seq_len, dtype=torch.float32, device=q.device)  # Shape: (max_seq_len,)

    # Compute outer product: position * frequency
    # freqs[m, i] = m * θ_i for position m and frequency i
    freqs = torch.outer(t, inv_freq)  # Shape: (max_seq_len, head_dim // 2)

    # Precompute cos and sin for all positions
    if not freqs.isfinite().all():
        raise ValueError("angle outside FP32")
    cos_table = torch.cos(freqs)  # Shape: (max_seq_len, head_dim // 2)
    sin_table = torch.sin(freqs)  # Shape: (max_seq_len, head_dim // 2)

    # Step 3: Index cos/sin tables using position_ids (KEY STEP for offset support)
    # position_ids: (batch_size, seq_len)
    # We need to gather the corresponding cos/sin values
    cos = cos_table[position_ids]  # Shape: (batch_size, seq_len, head_dim // 2)
    sin = sin_table[position_ids]  # Shape: (batch_size, seq_len, head_dim // 2)

    # Step 4: Reshape for broadcasting with (batch_size, num_heads, seq_len, head_dim)
    # Add num_heads dimension
    cos = cos.unsqueeze(1)  # Shape: (batch_size, 1, seq_len, head_dim // 2)
    sin = sin.unsqueeze(1)  # Shape: (batch_size, 1, seq_len, head_dim // 2)

    # Step 5: Apply rotation using complex number representation
    # Reshape q and k to treat consecutive dimension pairs as complex numbers
    # (batch_size, num_heads, seq_len, head_dim) -> (batch_size, num_heads, seq_len, head_dim // 2, 2)
    q_reshaped = q.reshape(batch_size, num_heads, seq_len, head_dim // 2, 2)
    k_reshaped = k.reshape(batch_size, num_heads, seq_len, head_dim // 2, 2)

    # Extract real and imaginary parts
    # For dimension pair (2i, 2i+1), treat 2i as real, 2i+1 as imaginary
    q_real = q_reshaped[..., 0]  # Shape: (batch_size, num_heads, seq_len, head_dim // 2)
    q_imag = q_reshaped[..., 1]  # Shape: (batch_size, num_heads, seq_len, head_dim // 2)
    k_real = k_reshaped[..., 0]
    k_imag = k_reshaped[..., 1]

    # Complex rotation: (a + bi) * (cos + i*sin) = (a*cos - b*sin) + i*(a*sin + b*cos)
    q_rotated_real = q_real * cos - q_imag * sin
    q_rotated_imag = q_real * sin + q_imag * cos
    k_rotated_real = k_real * cos - k_imag * sin
    k_rotated_imag = k_real * sin + k_imag * cos

    # Step 6: Reshape back to original shape
    q_rotated = torch.stack([q_rotated_real, q_rotated_imag], dim=-1)
    k_rotated = torch.stack([k_rotated_real, k_rotated_imag], dim=-1)

    q_rotated = q_rotated.reshape(batch_size, num_heads, seq_len, head_dim)
    k_rotated = k_rotated.reshape(batch_size, num_heads, seq_len, head_dim)

    return q_rotated.to(q.dtype), k_rotated.to(k.dtype)


# Alternative implementation without complex number representation (more explicit)
def apply_rotary_pos_emb_explicit(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    max_seq_len: int = 2048,
    base: int = 10000
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Alternative explicit implementation without using complex number abstraction.
    More verbose but shows the rotation formula directly.
    """
    _validate(q, k, position_ids, max_seq_len, base)
    batch_size, num_heads, seq_len, head_dim = q.shape

    # Compute inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=q.device) / head_dim))

    # Precompute cos/sin tables
    t = torch.arange(max_seq_len, dtype=torch.float32, device=q.device)
    freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)

    # Duplicate to cover all head_dim dimensions (each pair uses same freq)
    # We need to expand (max_seq_len, head_dim // 2) -> (max_seq_len, head_dim)
    # by repeating each frequency twice
    if not freqs.isfinite().all():
        raise ValueError("angle outside FP32")
    cos_table = torch.cos(freqs).repeat_interleave(2, dim=1)  # (max_seq_len, head_dim)
    sin_table = torch.sin(freqs).repeat_interleave(2, dim=1)  # (max_seq_len, head_dim)

    # Index by position_ids
    cos = cos_table[position_ids]  # (batch_size, seq_len, head_dim)
    sin = sin_table[position_ids]  # (batch_size, seq_len, head_dim)

    # Reshape for broadcasting
    cos = cos.unsqueeze(1)  # (batch_size, 1, seq_len, head_dim)
    sin = sin.unsqueeze(1)  # (batch_size, 1, seq_len, head_dim)

    # Create negation pattern for rotation
    # For pairs (x0, x1), (x2, x3), ..., we need (-x1, x0), (-x3, x2), ...
    q_neg = torch.stack([-q[..., 1::2], q[..., 0::2]], dim=-1).reshape_as(q)
    k_neg = torch.stack([-k[..., 1::2], k[..., 0::2]], dim=-1).reshape_as(k)

    # Apply rotation
    q_rotated = q * cos + q_neg * sin
    k_rotated = k * cos + k_neg * sin

    return q_rotated.to(q.dtype), k_rotated.to(k.dtype)
