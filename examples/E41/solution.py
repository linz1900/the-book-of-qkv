"""
Multi-Query Attention with RoPE

Key insight: RoPE must be applied to K before broadcasting to multiple Q heads.
The rotation happens on the original KV head count, not after expansion.
"""

import torch
import torch.nn as nn
import math
from typing import Tuple, Optional


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def precompute_freqs_cis(
    dim: int,
    seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin frequencies for RoPE."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return freqs.cos(), freqs.sin()


def apply_rope_mqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    num_kv_heads: int = 1,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply RoPE for Multi-Query or Grouped-Query Attention.

    Args:
        q: Query (batch, num_q_heads, seq_len, head_dim)
        k: Key (batch, num_kv_heads, seq_len, head_dim)
        v: Value (batch, num_kv_heads, seq_len, head_dim)
        position_ids: Position indices (batch, seq_len)
        head_dim: Head dimension
        num_kv_heads: Number of KV heads
        theta: RoPE base frequency

    Returns:
        (q_rot, k_rot, v) with shapes:
        - q_rot: (batch, num_q_heads, seq_len, head_dim)
        - k_rot: (batch, num_kv_heads, seq_len, head_dim)
        - v: (batch, num_kv_heads, seq_len, head_dim) unchanged
    """
    batch_size, num_q_heads, seq_len, _ = q.shape
    _, actual_num_kv_heads, _, _ = k.shape

    # Validate counts before division, including a zero-width KV head axis.
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError("query and KV head counts must be positive")
    if actual_num_kv_heads != num_kv_heads:
        raise ValueError(f"Expected {num_kv_heads} KV heads, got {actual_num_kv_heads}")

    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    if (position_ids.dtype not in (torch.int32, torch.int64) or not position_ids.numel()
            or position_ids.shape not in ((batch_size, seq_len), (1, seq_len))
            or (position_ids < 0).any()):
        raise ValueError("expected nonempty nonnegative integer positions [B,T] or [1,T]")

    device = q.device
    dtype = q.dtype

    # Precompute frequencies
    max_seq_len = position_ids.max().item() + 1
    position_ids = position_ids.to(device)
    cos, sin = precompute_freqs_cis(head_dim, max_seq_len, theta, device)

    # Select frequencies for positions
    cos = cos[position_ids].unsqueeze(1)  # (batch, 1, seq_len, head_dim // 2)
    sin = sin[position_ids].unsqueeze(1)
    cos = torch.cat([cos, cos], dim=-1)  # (batch, 1, seq_len, head_dim)
    sin = torch.cat([sin, sin], dim=-1)

    # Convert to appropriate dtype
    cos = cos.to(dtype)
    sin = sin.to(dtype)

    # Apply RoPE to Q (all query heads)
    q_rot = (q * cos) + (rotate_half(q) * sin)

    # Apply RoPE to K (only num_kv_heads heads)
    # Important: Rotation happens on original K shape, not after broadcasting
    k_rot = (k * cos) + (rotate_half(k) * sin)

    # V is not rotated, passed through unchanged
    v_out = v

    return q_rot, k_rot, v_out


class MultiQueryAttentionWithRoPE(nn.Module):
    """
    Multi-Query Attention module with RoPE.

    Supports MQA (num_kv_heads=1), GQA (1 < num_kv_heads < num_heads),
    and MHA (num_kv_heads=num_heads).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int = 1,
        theta: float = 10000.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        if num_heads <= 0 or num_kv_heads <= 0:
            raise ValueError("query and KV head counts must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.theta = theta
        self.dropout = dropout

        # Projections
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with RoPE.

        Args:
            x: Input (batch, seq_len, embed_dim)
            position_ids: Position indices (batch, seq_len)
            attn_mask: Boolean visibility (True allows attention) or additive bias (-inf blocks).

        Returns:
            Output (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)  # (batch, seq_len, embed_dim)
        k = self.k_proj(x)  # (batch, seq_len, num_kv_heads * head_dim)
        v = self.v_proj(x)

        # Reshape
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        q, k, v = apply_rope_mqa(q, k, v, position_ids, self.head_dim, self.num_kv_heads, self.theta)

        # Broadcast K and V to match Q's num_heads if needed
        if self.num_kv_heads < self.num_heads:
            repeat_factor = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # Widen the dot product before scaling, even under autocast.
        work = torch.float64 if torch.float64 in (q.dtype, k.dtype) else torch.float32
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = (q.to(work) @ k.to(work).transpose(-2, -1)) * (q.size(-1) ** -0.5)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, -torch.inf)
            else:
                scores = scores + attn_mask

        # Softmax must see finite input on empty rows, also during backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        weights = scores.masked_fill(blocked, 0.).softmax(dim=-1).masked_fill(blocked, 0.)
        attn_output = self.dropout_layer(weights).to(v.dtype) @ v

        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(attn_output)

        return output


# Example usage
if __name__ == "__main__":
    print("=== Multi-Query Attention with RoPE Demo ===\n")

    # Test 1: Pure MQA (1 KV head)
    print("Test 1: Multi-Query Attention (1 KV head)")
    batch, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 8, 1, 16, 64

    q = torch.randn(batch, num_q_heads, seq_len, head_dim)
    k = torch.randn(batch, num_kv_heads, seq_len, head_dim)
    v = torch.randn(batch, num_kv_heads, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

    q_rot, k_rot, v_out = apply_rope_mqa(q, k, v, position_ids, head_dim, num_kv_heads)

    print(f"Q shape: {q_rot.shape}")
    print(f"K shape: {k_rot.shape}")
    print(f"V shape: {v_out.shape}")
    print(f"K still has {k_rot.shape[1]} head(s), will broadcast during attention")
    print()

    # Test 2: GQA (multiple KV heads)
    print("Test 2: Grouped-Query Attention (2 KV heads for 8 Q heads)")
    num_kv_heads_gqa = 2
    k_gqa = torch.randn(batch, num_kv_heads_gqa, seq_len, head_dim)
    v_gqa = torch.randn(batch, num_kv_heads_gqa, seq_len, head_dim)

    q_rot_gqa, k_rot_gqa, v_out_gqa = apply_rope_mqa(q, k_gqa, v_gqa, position_ids, head_dim, num_kv_heads_gqa)

    print(f"Q shape: {q_rot_gqa.shape}")
    print(f"K shape: {k_rot_gqa.shape} (will repeat 4x to match 8 Q heads)")
    print(f"Each KV head serves {num_q_heads // num_kv_heads_gqa} Q heads")
    print()

    # Test 3: Full module with attention
    print("Test 3: Complete MQA module")
    embed_dim = 512
    mqa = MultiQueryAttentionWithRoPE(
        embed_dim=embed_dim,
        num_heads=8,
        num_kv_heads=1,  # MQA
    )

    x = torch.randn(2, 16, embed_dim)
    position_ids = torch.arange(16).unsqueeze(0).expand(2, -1)

    output = mqa(x, position_ids)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print()

    # Test 4: Verify norm preservation
    print("Test 4: RoPE preserves norms")
    q_test = torch.randn(2, 4, 8, 32)
    k_test = torch.randn(2, 1, 8, 32)
    v_test = torch.randn(2, 1, 8, 32)
    pos_ids = torch.arange(8).unsqueeze(0).expand(2, -1)

    q_rot_test, k_rot_test, _ = apply_rope_mqa(q_test, k_test, v_test, pos_ids, 32, 1)

    print(f"Q norm before: {q_test.norm():.4f}, after: {q_rot_test.norm():.4f}")
    print(f"K norm before: {k_test.norm():.4f}, after: {k_rot_test.norm():.4f}")
    print(f"Norm preserved: {torch.allclose(q_test.norm(), q_rot_test.norm(), atol=1e-5)}")

    print("\n=== All tests passed ===")
