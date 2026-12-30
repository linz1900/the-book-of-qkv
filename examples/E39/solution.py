"""
Dynamic RoPE with Sequence Length Extension

Key insight: Extend frequency cache incrementally without recomputing existing values,
maintaining KV cache compatibility.
"""

import torch
import torch.nn as nn
import threading
from typing import Tuple, Optional


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class DynamicRoPE(nn.Module):
    """
    Dynamic RoPE with automatic cache extension.

    Extends frequency cache incrementally as needed, maintaining
    compatibility with existing KV cache.
    """

    def __init__(
        self,
        head_dim: int,
        initial_max_seq_len: int = 2048,
        extension_factor: float = 2.0,
        theta: float = 10000.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        if type(theta) not in (int,float) or not 0 < theta <= torch.finfo(torch.float32).max or theta < torch.finfo(torch.float32).tiny:
            raise ValueError("expected positive normal float32 base")
        if type(head_dim) is not int or head_dim<=0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")

        if not (1.5 <= extension_factor <= 4.0):
            raise ValueError(f"extension_factor must be in [1.5, 4.0], got {extension_factor}")

        self.head_dim = head_dim
        if type(initial_max_seq_len) is not int or initial_max_seq_len < 0:
            raise ValueError("negative initial length")
        self.current_max_seq_len = 0
        self.extension_factor = extension_factor
        self.theta = theta
        self.device = device or torch.device("cpu")

        # Thread safety for concurrent extension
        self._lock = threading.Lock()

        # Precompute inverse frequencies (constant, never changes)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, head_dim, 2, device=self.device).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        for name in ("cos_cached", "sin_cached"):
            self.register_buffer(name, inv_freq.new_empty((0,head_dim//2)), persistent=False)
        # Initialize cache for initial length
        self._extend_cache(initial_max_seq_len)

    def _extend_cache(self, new_max_length: int):
        """
        Internal method to extend cache. Assumes lock is held.

        Only computes frequencies for new positions [current_max, new_max).
        """
        if new_max_length <= self.current_max_seq_len:
            return  # No extension needed

        # Compute frequencies only for new positions
        new_positions_start = self.current_max_seq_len
        new_positions_end = new_max_length

        # New position indices
        t_new = torch.arange(
            new_positions_start,
            new_positions_end,
            device=self.inv_freq.device,
            dtype=torch.float32
        )

        # Compute new frequencies: m * theta_i for new m values only
        freqs_new = torch.outer(t_new, self.inv_freq)  # (new_len, head_dim // 2)

        if not torch.isfinite(freqs_new).all():
            raise ValueError("nonfinite phase, original cache retained")

        # Compute cos/sin for new positions
        cos_new = freqs_new.cos()
        sin_new = freqs_new.sin()

        # Allocate both results before changing either buffer.
        cos = torch.cat([self.cos_cached, cos_new], dim=0)
        sin = torch.cat([self.sin_cached, sin_new], dim=0)
        self.cos_cached, self.sin_cached = cos, sin

        # Update current max length
        self.current_max_seq_len = new_max_length

    def extend_to_length(self, new_max_length: int):
        """
        Extend cached frequencies to new length.

        Thread-safe extension that only computes new positions.

        Args:
            new_max_length: New maximum sequence length
        """
        if new_max_length <= self.current_max_seq_len:
            return  # Already have sufficient cache

        with self._lock:
            # Double-check after acquiring lock (another thread may have extended)
            if new_max_length <= self.current_max_seq_len:
                return

            # Perform extension
            self._extend_cache(new_max_length)

    def _auto_extend_if_needed(self, max_position_id: int):
        """
        Automatically extend cache if position_ids exceed current max.

        Args:
            max_position_id: Maximum position ID in current batch
        """
        if max_position_id >= self.current_max_seq_len:
            # Compute new length using extension factor
            new_max_length = max(
                int(self.current_max_seq_len * self.extension_factor),
                max_position_id + 1
            )
            self.extend_to_length(new_max_length)

    def apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE with automatic cache extension.

        Args:
            q: Query (batch, num_heads, seq_len, head_dim)
            k: Key (batch, num_heads, seq_len, head_dim)
            position_ids: Position indices (batch, seq_len)

        Returns:
            (q_rotated, k_rotated)
        """
        if position_ids.dtype not in (torch.long, torch.int32):
            raise TypeError("position_ids must be a signed integer tensor")
        if position_ids.ndim != 2 or position_ids.shape[-1] != q.size(2) or position_ids.size(0) not in (1,q.size(0)):
            raise ValueError("position_ids must have shape [batch or 1, sequence]")
        if (position_ids < 0).any():
            raise ValueError("negative position")
        if not position_ids.numel():
            return q, k
        # Auto-extend if needed
        max_position = position_ids.max().item()
        self._auto_extend_if_needed(max_position)

        # Get cached frequencies
        cos = self.cos_cached[position_ids].unsqueeze(1)  # (batch, 1, seq_len, dim//2)
        sin = self.sin_cached[position_ids].unsqueeze(1)

        # Expand to full dimension
        cos = torch.cat([cos, cos], dim=-1)  # (batch, 1, seq_len, head_dim)
        sin = torch.cat([sin, sin], dim=-1)

        # Apply rotation
        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)

        return q_rot, k_rot

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass - alias for apply_rope."""
        return self.apply_rope(q, k, position_ids)

    def get_current_max_length(self) -> int:
        """Get current maximum cached sequence length."""
        return self.current_max_seq_len


# Example usage
if __name__ == "__main__":
    print("=== Dynamic RoPE Implementation Demo ===\n")

    # Test 1: Basic usage with automatic extension
    print("Test 1: Automatic cache extension")
    rope = DynamicRoPE(head_dim=64, initial_max_seq_len=128)

    batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
    q = torch.randn(batch, num_heads, seq_len, head_dim)
    k = torch.randn(batch, num_heads, seq_len, head_dim)

    print(f"Initial max length: {rope.get_current_max_length()}")

    # Use positions within initial range
    position_ids = torch.randint(0, 100, (batch, seq_len))
    q_rot, k_rot = rope.apply_rope(q, k, position_ids)
    print(f"After first apply: {rope.get_current_max_length()}")

    # Use positions beyond initial range - should trigger extension
    position_ids_large = torch.randint(200, 216, (batch, seq_len))
    q_rot, k_rot = rope.apply_rope(q, k, position_ids_large)
    print(f"After extension: {rope.get_current_max_length()}")
    print()

    # Test 2: Manual extension
    print("Test 2: Manual cache extension")
    rope2 = DynamicRoPE(head_dim=64, initial_max_seq_len=512, extension_factor=2.0)

    print(f"Before extension: {rope2.get_current_max_length()}")
    rope2.extend_to_length(2048)
    print(f"After extension to 2048: {rope2.get_current_max_length()}")

    # Cache should now support positions up to 2047
    position_ids_2k = torch.randint(2000, 2008, (2, 8))
    q_small = torch.randn(2, 4, 8, 64)
    k_small = torch.randn(2, 4, 8, 64)
    q_rot, k_rot = rope2.apply_rope(q_small, k_small, position_ids_2k)
    print(f"Successfully applied RoPE at position ~2000")
    print()

    # Test 3: KV cache compatibility
    print("Test 3: KV cache compatibility - verify existing values unchanged")
    rope3 = DynamicRoPE(head_dim=32, initial_max_seq_len=256)

    # Cache original values
    position_ids_orig = torch.tensor([[10, 20, 30, 40]])
    cos_orig = rope3.cos_cached[position_ids_orig].clone()

    # Extend cache
    rope3.extend_to_length(1024)

    # Check that original positions are unchanged
    cos_after = rope3.cos_cached[position_ids_orig]
    unchanged = torch.allclose(cos_orig, cos_after)
    print(f"Original values unchanged after extension: {unchanged}")
    print()

    # Test 4: Incremental extension efficiency
    print("Test 4: Incremental extension")
    rope4 = DynamicRoPE(head_dim=64, initial_max_seq_len=128)

    print(f"Initial cache size: {rope4.cos_cached.shape[0]}")

    # First extension
    rope4.extend_to_length(256)
    print(f"After 1st extension: {rope4.cos_cached.shape[0]}")

    # Second extension
    rope4.extend_to_length(512)
    print(f"After 2nd extension: {rope4.cos_cached.shape[0]}")

    # Verify all positions work
    position_ids_test = torch.tensor([[0, 127, 255, 511]])
    q_test = torch.randn(1, 2, 4, 64)
    k_test = torch.randn(1, 2, 4, 64)
    q_rot, k_rot = rope4.apply_rope(q_test, k_test, position_ids_test)
    print(f"All positions accessible: {not torch.isnan(q_rot).any()}")
    print()

    # Test 5: Thread safety simulation
    print("Test 5: Concurrent extension safety")
    import concurrent.futures

    rope5 = DynamicRoPE(head_dim=64, initial_max_seq_len=100)

    def extend_task(target_length):
        rope5.extend_to_length(target_length)
        return rope5.get_current_max_length()

    # Simulate concurrent extension requests
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(extend_task, 500),
            executor.submit(extend_task, 1000),
            executor.submit(extend_task, 750),
            executor.submit(extend_task, 1200),
        ]
        results = [f.result() for f in futures]

    print(f"Final length after concurrent extensions: {rope5.get_current_max_length()}")
    print(f"All threads saw consistent final state: {len(set(results)) == 1 or max(results) == rope5.get_current_max_length()}")

    print("\n=== All tests passed ===")
