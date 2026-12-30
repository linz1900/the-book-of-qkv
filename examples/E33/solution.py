"""
RoPE (Rotary Position Embedding) Corrected implementation and explicit debugging exercise

This file contains:
1. BuggyRoPE - intentionally broken, opt in only for the debugging exercise
2. FixedRoPE - Correct implementation for reference (candidates should implement)

The bugs are realistic and production-like, causing:
- Broadcasting errors with cryptic messages
- Dimension misalignment in specific batch sizes
- Silent failures in edge cases
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class BuggyRoPE(nn.Module):
    """
    BUGGY implementation of Rotary Position Embedding.

    Contains multiple subtle shape bugs that occur during:
    1. Frequency computation and broadcasting
    2. Tensor reshaping for dimension pairing
    3. Applying rotations with cos/sin

    These bugs are realistic - they don't always crash immediately.
    Some bugs only manifest with specific batch sizes or sequence lengths.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        """
        Initialize RoPE module.

        Args:
            dim: Dimension of each attention head (must be even)
            max_seq_len: Maximum sequence length
            base: Base for frequency computation
        """
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Compute inverse frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def _compute_freqs(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Compute frequency matrix for given sequence length.

        BUG 1: Returns shape (seq_len, dim//2) but rotation needs (1, seq_len, 1, dim//2)
               Missing unsqueeze operations for proper broadcasting.

        Args:
            seq_len: Sequence length
            device: Device to create tensor on

        Returns:
            Frequency tensor - BUGGY SHAPE
        """
        positions = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(positions, self.inv_freq)  # (seq_len, dim//2)

        # BUG: Should unsqueeze to (1, seq_len, 1, dim//2) for broadcasting
        # But returns (seq_len, dim//2) instead
        return freqs

    def _apply_rotation(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """
        Apply rotary embedding to input tensor.

        BUGS in this method:
        - BUG 2: freqs shape incompatible with x_reshaped for broadcasting
        - BUG 3: cos/sin not properly expanded to match all dimensions

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads, head_dim)
            freqs: Frequency tensor - HAS WRONG SHAPE from _compute_freqs

        Returns:
            Rotated tensor - MAY CRASH or produce wrong results
        """
        batch_size, seq_len, num_heads, head_dim = x.shape

        # Reshape to pair consecutive dimensions
        # (batch, seq_len, heads, dim) -> (batch, seq_len, heads, dim//2, 2)
        x_reshaped = x.view(batch_size, seq_len, num_heads, head_dim // 2, 2)

        # BUG 2: freqs has shape (seq_len, dim//2)
        # Need shape (1, seq_len, 1, dim//2) to broadcast with x_reshaped
        # But only partially fixed here - missing head dimension
        cos_freqs = torch.cos(freqs).unsqueeze(0)  # (1, seq_len, dim//2) - WRONG!
        sin_freqs = torch.sin(freqs).unsqueeze(0)  # (1, seq_len, dim//2) - WRONG!

        # BUG 3: Broadcasting will fail here because:
        # x_reshaped[..., 0] has shape (batch, seq_len, heads, dim//2)
        # cos_freqs has shape (1, seq_len, dim//2)
        # These shapes are incompatible - missing head dimension!

        # This will raise: "The size of tensor a (num_heads) must match
        # the size of tensor b (dim//2) at non-singleton dimension X"
        x_rot1 = x_reshaped[..., 0] * cos_freqs - x_reshaped[..., 1] * sin_freqs
        x_rot2 = x_reshaped[..., 0] * sin_freqs + x_reshaped[..., 1] * cos_freqs

        # Stack and reshape back
        x_rotated = torch.stack([x_rot1, x_rot2], dim=-1)
        x_rotated = x_rotated.view(batch_size, seq_len, num_heads, head_dim)

        return x_rotated

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply RoPE to input tensor.

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads, head_dim)
            position_ids: Position indices of shape (batch_size, seq_len)
                         Currently not fully implemented in buggy version

        Returns:
            Rotated tensor of same shape as input (if it doesn't crash)
        """
        batch_size, seq_len, num_heads, head_dim = x.shape

        # Compute frequencies for the sequence length
        freqs = self._compute_freqs(seq_len, x.device)

        # Apply rotation - THIS WILL FAIL with broadcasting error
        return self._apply_rotation(x, freqs)


class FixedRoPE(nn.Module):
    """
    FIXED implementation of Rotary Position Embedding.

    This is the correct implementation that candidates should arrive at.
    All shape bugs are fixed with proper broadcasting.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        """
        Initialize RoPE module.

        Args:
            dim: Dimension of each attention head (must be even)
            max_seq_len: Maximum sequence length
            base: Base for frequency computation
        """
        super().__init__()

        if type(dim) is not int or dim <= 0 or dim % 2 != 0:
            raise ValueError(f"dim must be even, got {dim}")

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Store the Python scalar. A module cast must not round the frequencies.
        if not 1 <= base <= torch.finfo(torch.float64).max:
            raise ValueError("expected finite base >= 1")

    def _compute_freqs(self, seq_len, device):
        pos = torch.arange(seq_len, dtype=torch.float64, device=device)
        j = torch.arange(0, self.dim, 2, dtype=torch.float64, device=device)
        return torch.outer(pos, self.base ** (-j/self.dim))

    def _apply_rotation(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """
        Apply rotary embedding to input tensor.

        FIXED: All dimensions properly handled with correct broadcasting.

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads, head_dim)
            freqs: Frequency tensor of shape (seq_len, dim//2)

        Returns:
            Rotated tensor of same shape as input
        """
        batch_size, seq_len, num_heads, head_dim = x.shape

        # Reshape to separate dimension pairs
        # (batch, seq_len, heads, dim) -> (batch, seq_len, heads, dim//2, 2)
        x_reshaped = x.view(batch_size, seq_len, num_heads, head_dim // 2, 2)

        # FIXED: Properly broadcast freqs to match x_reshaped
        # freqs: (seq_len, dim//2) -> (1, seq_len, 1, dim//2)
        # This allows broadcasting with (batch, seq_len, heads, dim//2)
        if freqs.dim() == 2:
            freqs = freqs.unsqueeze(0)
        cos_freqs = torch.cos(freqs).to(x).unsqueeze(2)
        sin_freqs = torch.sin(freqs).to(x).unsqueeze(2)

        # CPU fast path. Each adjacent (a,b) represents a+ib. Multiplication by
        # cos(theta)+i*sin(theta) performs both coordinate updates in one pass.
        # Keep the explicit formula below for strided, half and device tensors.
        if (x.device.type == "cpu" and x.dtype in (torch.float32, torch.float64)
                and x.is_contiguous() and x.storage_offset() % 2 == 0
                and all(stride % 2 == 0 for stride in x_reshaped.stride()[:-1])):
            pairs = torch.view_as_complex(x_reshaped)
            phase = torch.complex(cos_freqs, sin_freqs)
            return torch.view_as_real(pairs * phase).reshape_as(x)

        # Extract the two elements of each dimension pair
        # x_reshaped[..., 0]: (batch, seq_len, heads, dim//2)
        # x_reshaped[..., 1]: (batch, seq_len, heads, dim//2)

        # Apply 2D rotation matrix:
        # [cos -sin] [x0]   [x0*cos - x1*sin]
        # [sin  cos] [x1] = [x0*sin + x1*cos]
        x_rot1 = x_reshaped[..., 0] * cos_freqs - x_reshaped[..., 1] * sin_freqs
        x_rot2 = x_reshaped[..., 0] * sin_freqs + x_reshaped[..., 1] * cos_freqs

        # Stack rotated components and reshape back
        # (batch, seq_len, heads, dim//2, 2) -> (batch, seq_len, heads, dim)
        x_rotated = torch.stack([x_rot1, x_rot2], dim=-1)
        x_rotated = x_rotated.view(batch_size, seq_len, num_heads, head_dim)

        return x_rotated

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply RoPE to input tensor.

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads, head_dim)
            position_ids: Optional position indices (batch_size, seq_len)
                         If None, uses sequential positions [0, 1, 2, ...]

        Returns:
            Rotated tensor of same shape as input
        """
        if x.ndim != 4 or not x.is_floating_point():
            raise ValueError("expected floating [B,T,H,D]")
        batch_size, seq_len, num_heads, head_dim = x.shape

        if head_dim != self.dim:
            raise ValueError(
                f"Input head_dim ({head_dim}) doesn't match RoPE dim ({self.dim})"
            )

        if position_ids is None:
            freqs = self._compute_freqs(seq_len, x.device)
        else:
            if position_ids.shape != (batch_size,seq_len) or position_ids.dtype not in (torch.int32,torch.int64):
                raise ValueError("expected integer [B,T] position IDs")
            if (position_ids < 0).any():
                raise ValueError("negative position")
            idx=position_ids.to(device=x.device,dtype=torch.long)
            if (idx > 2**53-1).any(): raise ValueError("inexact position range")
            j=torch.arange(0,self.dim,2,dtype=torch.float64,device=x.device)
            freqs=idx.double()[...,None] * self.base**(-j/self.dim)

        # Apply rotation
        return self._apply_rotation(x, freqs)


def apply_rope(
    x: torch.Tensor,
    dim: int,
    max_seq_len: int = 2048,
    base: float = 10000.0,
    use_fixed: bool = True
) -> torch.Tensor:
    """
    Convenience function to apply RoPE.

    Args:
        x: Input tensor of shape (batch_size, seq_len, num_heads, head_dim)
        dim: Head dimension
        max_seq_len: Maximum sequence length
        base: Base for frequency computation
        use_fixed: If True, use fixed implementation; otherwise use buggy version

    Returns:
        Rotated tensor

    Raises:
        RuntimeError: If using buggy version, may raise broadcasting errors
    """
    if use_fixed:
        rope = FixedRoPE(dim, max_seq_len, base)
    else:
        rope = BuggyRoPE(dim, max_seq_len, base)

    rope = rope.to(x.device)
    return rope(x)


# Example usage demonstrating the bug
if __name__ == "__main__":
    print("=== RoPE Shape Bug Demonstration ===\n")

    # Test case that exposes the bug
    batch_size, seq_len, num_heads, head_dim = 2, 10, 8, 64
    x = torch.randn(batch_size, seq_len, num_heads, head_dim)

    print(f"Input shape: {x.shape}")
    print(f"Expected output shape: {x.shape}\n")

    # Try buggy implementation
    print("1. Testing BUGGY implementation:")
    try:
        buggy_rope = BuggyRoPE(dim=head_dim)
        buggy_output = buggy_rope(x)
        print(f"   Buggy output shape: {buggy_output.shape}")
        print("   ⚠️  UNEXPECTED: Buggy code didn't crash!")
    except RuntimeError as e:
        print(f"   ❌ CRASHED with error:")
        print(f"   {str(e)[:150]}...")
    print()

    # Try fixed implementation
    print("2. Testing FIXED implementation:")
    try:
        fixed_rope = FixedRoPE(dim=head_dim)
        fixed_output = fixed_rope(x)
        print(f"   ✅ Fixed output shape: {fixed_output.shape}")

        # Verify norm preservation
        input_norm = torch.norm(x, dim=-1).mean()
        output_norm = torch.norm(fixed_output, dim=-1).mean()
        print(f"   ✅ Norm preserved: {input_norm:.4f} ≈ {output_norm:.4f}")

        # Verify position dependency
        pos_0 = fixed_output[0, 0, 0, :]
        pos_1 = fixed_output[0, 1, 0, :]
        print(f"   ✅ Positions differ: {not torch.allclose(pos_0, pos_1)}")

    except RuntimeError as e:
        print(f"   ❌ Fixed version crashed: {e}")

    print("\n=== Debug the bugs and fix FixedRoPE! ===")
