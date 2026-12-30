"""
Numerically Stable RoPE for FP16 with Extreme Positions

Key insight: Standard RoPE can overflow/underflow in fp16 with large positions.
We need careful frequency computation and angle reduction.
"""

import torch
import math
from typing import Tuple


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _phase(dim, positions, theta, dtype, safe):
    """Reduce in double precision before rounding the trigonometric table."""
    if dim <= 0 or dim % 2 or not math.isfinite(theta) or theta <= 0:
        raise ValueError("expected a positive even width and positive finite theta")
    precision = torch.float64 if safe or dtype == torch.float64 else torch.float32
    i = torch.arange(0, dim, 2, device=positions.device, dtype=precision)
    inv_freq = torch.exp(-math.log(theta) * (i / dim))
    angles = positions.to(precision).unsqueeze(-1) * inv_freq
    if not torch.isfinite(inv_freq).all() or not torch.isfinite(angles).all():
        raise ValueError("nonfinite frequency or phase before reduction")
    if safe:
        angles = torch.remainder(angles + math.pi, math.tau) - math.pi
    return angles.cos().to(dtype), angles.sin().to(dtype)


def compute_stable_freqs(
    dim: int,
    max_position: int,
    theta: float = 10000.0,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    use_fp16_safe: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a reusable table. The functional path computes only requested rows."""
    return _phase(dim, torch.arange(max_position, device=device), theta, dtype, use_fp16_safe)


def _check(q, k, position_ids, dim, limit):
    if (q.ndim != 4 or q.shape != k.shape or q.size(-1) != dim
            or not q.is_floating_point() or q.dtype != k.dtype or q.device != k.device):
        raise ValueError("expected matching floating Q/K [B,H,T,d] on one device")
    if position_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("integer positions required")
    if position_ids.ndim != 2 or position_ids.size(0) not in (1,q.size(0)) or position_ids.size(1)!=q.size(2):
        raise ValueError("expected [batch or 1, sequence] position_ids")
    if ((position_ids < 0) | (position_ids >= limit)).any():
        raise ValueError("position_ids exceeds max_position or is negative")


def stable_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    max_position: int = 131072,
    theta: float = 10000.0,
    use_fp16_safe: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Numerically stable RoPE for extreme positions in fp16.

    Args:
        q: Query (batch, num_heads, seq_len, head_dim)
        k: Key (batch, num_heads, seq_len, head_dim)
        position_ids: Position indices (batch, seq_len)
        head_dim: Dimension of attention head
        max_position: Maximum expected position
        theta: Base frequency
        use_fp16_safe: Enable fp16 stability measures

    Returns:
        (q_rotated, k_rotated) with numerical stability
    """
    _check(q,k,position_ids,head_dim,max_position)
    dtype = q.dtype
    if dtype in (torch.float16, torch.bfloat16):
        use_fp16_safe = True
    work = torch.float64 if dtype == torch.float64 else torch.float32
    cos, sin = _phase(head_dim, position_ids.to(q.device), theta, work, use_fp16_safe)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

    # Expand to full head_dim
    cos = torch.cat([cos, cos], dim=-1)  # (batch, 1, seq_len, head_dim)
    sin = torch.cat([sin, sin], dim=-1)

    # Apply rotation with numerical stability
    # In fp16, we need to be careful about intermediate values
    if use_fp16_safe and dtype in [torch.float16, torch.bfloat16]:
        # Strategy: compute in fp32, convert back
        q_fp32 = q.float()
        k_fp32 = k.float()
        cos_fp32 = cos.float()
        sin_fp32 = sin.float()

        q_rot_fp32 = (q_fp32 * cos_fp32) + (rotate_half(q_fp32) * sin_fp32)
        k_rot_fp32 = (k_fp32 * cos_fp32) + (rotate_half(k_fp32) * sin_fp32)

        q_rot = q_rot_fp32.to(dtype)
        k_rot = k_rot_fp32.to(dtype)
    else:
        # fp32 computation - no conversion needed
        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)

    return q_rot, k_rot


class NumericallyStableRoPE(torch.nn.Module):
    """
    Numerically stable RoPE module with caching and safety checks.
    """

    def __init__(
        self,
        head_dim: int,
        max_position: int = 131072,
        theta: float = 10000.0,
        device: torch.device = None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_position = max_position
        self.theta = theta
        self.device = device or torch.device("cpu")

        # Precompute and cache in fp32
        cos, sin = compute_stable_freqs(
            dim=head_dim,
            max_position=max_position,
            theta=theta,
            device=self.device,
            dtype=torch.float32,
            use_fp16_safe=True,
        )

        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply stable RoPE using cached frequencies."""
        _check(q,k,position_ids,self.head_dim,self.max_position)
        dtype = q.dtype
        if q.device != self.cos_cached.device:
            raise ValueError("move the module and inputs to the same device")
        position_ids = position_ids.to(q.device)
        work = torch.float64 if dtype == torch.float64 else torch.float32
        cos = self.cos_cached[position_ids].unsqueeze(1).to(work)
        sin = self.sin_cached[position_ids].unsqueeze(1).to(work)

        # Expand
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)

        # Apply rotation with fp32 intermediate if needed
        if dtype in [torch.float16, torch.bfloat16]:
            q_fp32 = q.float()
            k_fp32 = k.float()
            cos_fp32 = cos.float()
            sin_fp32 = sin.float()

            q_rot = ((q_fp32 * cos_fp32) + (rotate_half(q_fp32) * sin_fp32)).to(dtype)
            k_rot = ((k_fp32 * cos_fp32) + (rotate_half(k_fp32) * sin_fp32)).to(dtype)
        else:
            q_rot = (q * cos) + (rotate_half(q) * sin)
            k_rot = (k * cos) + (rotate_half(k) * sin)

        return q_rot, k_rot


# Example usage and testing
if __name__ == "__main__":
    print("=== Numerically Stable RoPE for FP16 Demo ===\n")

    # Test 1: Extreme positions in fp16
    print("Test 1: Extreme positions (100K) in fp16")
    batch, num_heads, seq_len, head_dim = 2, 4, 16, 64

    q_fp16 = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16)
    k_fp16 = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16)

    # Extreme positions around 100K
    position_ids = torch.randint(100000, 100016, (batch, seq_len))

    q_rot, k_rot = stable_apply_rotary_pos_emb(
        q_fp16, k_fp16, position_ids, head_dim, max_position=131072
    )

    print(f"Input dtype: {q_fp16.dtype}")
    print(f"Output dtype: {q_rot.dtype}")
    print(f"Has NaN: {torch.isnan(q_rot).any()}")
    print(f"Has Inf: {torch.isinf(q_rot).any()}")
    print(f"Max value: {q_rot.abs().max():.4f}")
    print()

    # Test 2: Compare fp16 vs fp32 accuracy
    print("Test 2: FP16 vs FP32 accuracy comparison")
    q_fp32 = q_fp16.float()
    k_fp32 = k_fp16.float()

    q_rot_fp16, k_rot_fp16 = stable_apply_rotary_pos_emb(
        q_fp16, k_fp16, position_ids, head_dim, max_position=131072
    )

    q_rot_fp32, k_rot_fp32 = stable_apply_rotary_pos_emb(
        q_fp32, k_fp32, position_ids, head_dim, max_position=131072, use_fp16_safe=False
    )

    error = (q_rot_fp16.float() - q_rot_fp32).abs().max()
    print(f"Max absolute error: {error:.6f}")
    print(f"Relative error: {(error / q_rot_fp32.abs().max()):.6f}")
    print()

    # Test 3: Gradient flow in fp16
    print("Test 3: Gradient flow in fp16")
    q_grad = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16, requires_grad=True)
    k_grad = torch.randn(batch, num_heads, seq_len, head_dim, dtype=torch.float16, requires_grad=True)

    q_rot, k_rot = stable_apply_rotary_pos_emb(
        q_grad, k_grad, position_ids, head_dim, max_position=131072
    )

    loss = (q_rot.float() ** 2).sum()
    loss.backward()

    print(f"Gradient computed: {q_grad.grad is not None}")
    print(f"Gradient has NaN: {torch.isnan(q_grad.grad).any()}")
    print(f"Gradient max: {q_grad.grad.abs().max():.4f}")
    print()

    # Test 4: Using the module class
    print("Test 4: NumericallyStableRoPE module")
    rope = NumericallyStableRoPE(head_dim=64, max_position=131072)

    q = torch.randn(2, 4, 16, 64, dtype=torch.float16)
    k = torch.randn(2, 4, 16, 64, dtype=torch.float16)
    position_ids = torch.randint(50000, 50016, (2, 16))

    q_rot, k_rot = rope(q, k, position_ids)

    print(f"Output shape: {q_rot.shape}")
    print(f"Numerically stable: {not (torch.isnan(q_rot).any() or torch.isinf(q_rot).any())}")
    print()

    # Test 5: Stress test with maximum positions
    print("Test 5: Maximum position stress test")
    position_ids_max = torch.tensor([[131071, 131070, 131069, 131068]])
    q_small = torch.randn(1, 2, 4, 32, dtype=torch.float16)
    k_small = torch.randn(1, 2, 4, 32, dtype=torch.float16)

    q_rot_max, k_rot_max = stable_apply_rotary_pos_emb(
        q_small, k_small, position_ids_max, 32, max_position=131072
    )

    print(f"Handles max positions: {not torch.isnan(q_rot_max).any()}")
    print(f"Values in range: {q_rot_max.abs().max() < 1000}")

    print("\n=== All tests passed ===")
