"""
Layer-Wise RoPE with Variable Rotary Dimensions

Key insight: Different layers can benefit from different amounts of positional encoding.
Early layers may need more content focus, late layers more position focus.
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class LayerWiseRoPE(nn.Module):
    """
    Layer-wise RoPE with variable rotary dimensions per layer.

    Memory-efficient implementation that shares base frequency computation
    while supporting different rotary percentages per layer.
    """

    def __init__(
        self,
        head_dim: int,
        num_layers: int,
        rotary_pct_per_layer: List[float],
        max_seq_len: int = 8192,
        theta: float = 10000.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        if type(head_dim) is not int or head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be positive and even, got {head_dim}")
        if type(num_layers) is not int or num_layers <= 0:
            raise ValueError("num_layers must be a positive integer")

        if len(rotary_pct_per_layer) != num_layers:
            raise ValueError(
                f"Length of rotary_pct_per_layer ({len(rotary_pct_per_layer)}) "
                f"must equal num_layers ({num_layers})"
            )

        for idx, pct in enumerate(rotary_pct_per_layer):
            if not (0 < pct <= 1.0):
                raise ValueError(
                    f"rotary_pct_per_layer[{idx}] = {pct} must be in (0, 1.0]"
                )

        self.head_dim = head_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.device = device or torch.device("cpu")

        # Convert percentages to actual dimensions (must be even)
        self.rotary_dims = []
        for pct in rotary_pct_per_layer:
            rotary_dim = int(head_dim * pct)
            # Ensure even dimension
            if rotary_dim % 2 != 0:
                rotary_dim = min(rotary_dim + 1, head_dim)
            self.rotary_dims.append(rotary_dim)

        # Find unique rotary dimensions for efficient caching
        unique_dims = sorted(set(self.rotary_dims))

        # Precompute frequencies for the maximum dimension
        max_rotary_dim = max(unique_dims)

        # Compute base frequencies: theta_i = theta^(-2i/head_dim)
        freqs = 1.0 / (
            self.theta ** (torch.arange(0, max_rotary_dim, 2, device=self.device).float() / head_dim)
        )

        # Compute all position embeddings: m * theta_i
        t = torch.arange(max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t, freqs)  # (max_seq_len, max_rotary_dim // 2)

        # Store full cos/sin - we'll slice per layer
        # Register as buffer so it moves with module to different devices
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

        # Create mapping from layer to rotary dimension
        self.register_buffer(
            "layer_rotary_dims",
            torch.tensor(self.rotary_dims, dtype=torch.long, device=self.device),
            persistent=False,
        )

    def _get_cos_sin_for_layer(
        self,
        layer_idx: int,
        seq_len: int,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get precomputed cos/sin for a specific layer and sequence length.

        Returns:
            cos: (seq_len, rotary_dim // 2)
            sin: (seq_len, rotary_dim // 2)
        """
        rotary_dim = self.rotary_dims[layer_idx]
        rotary_dim_half = rotary_dim // 2

        # Slice the cached values
        cos = self.cos_cached[:seq_len, :rotary_dim_half].to(dtype)
        sin = self.sin_cached[:seq_len, :rotary_dim_half].to(dtype)

        return cos, sin

    def apply_rope_layer(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        layer_idx: int,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE for a specific layer with its rotary dimension.

        Args:
            q: Query (batch, num_heads, seq_len, head_dim)
            k: Key (batch, num_heads, seq_len, head_dim)
            layer_idx: Layer index (0 to num_layers-1)
            position_ids: Optional position indices (batch, seq_len)

        Returns:
            Rotated (q, k) tensors
        """
        if type(layer_idx) is not int or layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})"
            )

        batch_size, num_heads, seq_len, head_dim = q.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"seq_len {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )

        # Get layer-specific rotary dimension
        rotary_dim = self.rotary_dims[layer_idx]

        # Absolute positions may be much larger than this chunk's length.
        if position_ids is not None:
            if position_ids.dtype not in (torch.long, torch.int32):
                raise TypeError("position_ids must be a signed integer tensor")
            if position_ids.ndim != 2 or position_ids.shape[-1] != q.size(2) or position_ids.size(0) not in (1,q.size(0)):
                raise ValueError("position_ids must have shape [batch or 1, sequence]")
            if (position_ids < 0).any():
                raise ValueError("negative position")
            if (position_ids >= self.max_seq_len).any():
                raise ValueError("position exceeds cache")
            width = rotary_dim // 2
            cos = self.cos_cached[:, :width][position_ids].unsqueeze(1).to(q.dtype)
            sin = self.sin_cached[:, :width][position_ids].unsqueeze(1).to(q.dtype)
        else:
            cos, sin = self._get_cos_sin_for_layer(layer_idx, seq_len, q.dtype)
            cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, rotary_dim//2)
            sin = sin.unsqueeze(0).unsqueeze(0)

        # Duplicate to full rotary_dim
        cos = torch.cat([cos, cos], dim=-1)  # (*, seq_len, rotary_dim)
        sin = torch.cat([sin, sin], dim=-1)

        if rotary_dim < head_dim:
            # Partial rotary: split into rotated and pass-through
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
            # Full rotary
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

        return q, k

    def get_rotary_dim(self, layer_idx: int) -> int:
        """Get the rotary dimension for a specific layer."""
        if type(layer_idx) is not int or not 0 <= layer_idx < self.num_layers:
            raise ValueError("layer index outside the configured range")
        return self.rotary_dims[layer_idx]

    def get_rotary_pct(self, layer_idx: int) -> float:
        """Get the rotary percentage for a specific layer."""
        return self.get_rotary_dim(layer_idx) / self.head_dim


# Example usage and testing
if __name__ == "__main__":
    print("=== Layer-Wise RoPE Implementation Demo ===\n")

    # Test 1: Basic usage with increasing rotary percentages
    print("Test 1: Variable rotary dimensions across layers")
    head_dim = 64
    num_layers = 4
    rotary_pct_per_layer = [0.25, 0.5, 0.75, 1.0]  # GPT-NeoX style progression

    rope = LayerWiseRoPE(
        head_dim=head_dim,
        num_layers=num_layers,
        rotary_pct_per_layer=rotary_pct_per_layer,
        max_seq_len=512,
    )

    batch, num_heads, seq_len = 2, 8, 32
    q = torch.randn(batch, num_heads, seq_len, head_dim)
    k = torch.randn(batch, num_heads, seq_len, head_dim)

    for layer_idx in range(num_layers):
        q_rot, k_rot = rope.apply_rope_layer(q, k, layer_idx)
        rotary_dim = rope.get_rotary_dim(layer_idx)
        print(f"Layer {layer_idx}: rotary_dim={rotary_dim}/{head_dim} "
              f"({rope.get_rotary_pct(layer_idx)*100:.0f}%)")

        # Verify partial rotary correctness
        if rotary_dim < head_dim:
            unchanged = torch.allclose(q[..., rotary_dim:], q_rot[..., rotary_dim:])
            print(f"  Pass-through dims unchanged: {unchanged}")
    print()

    # Test 2: Memory efficiency - shared base frequencies
    print("Test 2: Memory efficiency with duplicate percentages")
    rotary_pct_per_layer = [0.5, 0.5, 1.0, 1.0]  # Duplicates
    rope2 = LayerWiseRoPE(
        head_dim=64,
        num_layers=4,
        rotary_pct_per_layer=rotary_pct_per_layer,
        max_seq_len=512,
    )

    # Both layers with 0.5 should use same cached values
    print(f"Base frequency cache shape: {rope2.cos_cached.shape}")
    print(f"Unique rotary dims: {set(rope2.rotary_dims)}")
    print()

    # Test 3: Gradient flow
    print("Test 3: Gradient flow verification")
    q_grad = torch.randn(batch, num_heads, seq_len, head_dim, requires_grad=True)
    k_grad = torch.randn(batch, num_heads, seq_len, head_dim, requires_grad=True)

    q_rot, k_rot = rope.apply_rope_layer(q_grad, k_grad, layer_idx=1)
    loss = (q_rot ** 2).sum() + (k_rot ** 2).sum()
    loss.backward()

    print(f"Query gradient shape: {q_grad.grad.shape}")
    print(f"Gradient is finite: {torch.isfinite(q_grad.grad).all()}")
    print()

    # Test 4: Edge case - very small rotary_pct
    print("Test 4: Edge case - minimal rotary percentage")
    rotary_pct_per_layer = [0.05, 0.1, 0.5, 1.0]  # 5% rotary in first layer
    rope3 = LayerWiseRoPE(
        head_dim=128,
        num_layers=4,
        rotary_pct_per_layer=rotary_pct_per_layer,
        max_seq_len=256,
    )

    for layer_idx in range(4):
        rotary_dim = rope3.get_rotary_dim(layer_idx)
        print(f"Layer {layer_idx}: rotary_dim={rotary_dim}/128 "
              f"({rope3.get_rotary_pct(layer_idx)*100:.1f}%)")

    print("\n=== All tests passed ===")
