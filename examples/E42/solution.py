"""
RoPE Cache Precomputation and Reuse

Key insight: Precompute cos/sin for all positions once, share across batches.
Critical for high-throughput inference serving.
"""

import torch
import statistics
import threading
from typing import Tuple, List, Optional, Dict
import time


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RoPECacheManager:
    """
    Thread-safe RoPE cache manager for efficient inference.

    Precomputes and caches cos/sin values for reuse across batches.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        device: Optional[torch.device] = None,
        theta: float = 10000.0,
        dtype: torch.dtype = torch.float32,
    ):
        if type(theta) not in (int,float) or not 0 < theta <= torch.finfo(torch.float32).max or theta < torch.finfo(torch.float32).tiny:
            raise ValueError("expected positive normal float32 base")
        if type(head_dim) is not int or head_dim<=0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")

        if type(max_seq_len) is not int or max_seq_len <= 0:
            raise ValueError("positive integer capacity required")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("expected floating cache storage")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        # Thread safety
        self._lock = threading.RLock()

        # Cache statistics
        self.cache_hits = 0
        self.cache_misses = 0

        # Precompute full cache
        self._precompute_cache()

    def _precompute_cache(self):
        """Precompute cos/sin for all positions."""
        with self._lock:
            # Compute inverse frequencies
            inv_freq = 1.0 / (
                self.theta ** (torch.arange(0, self.head_dim, 2, device=self.device).float() / self.head_dim)
            )

            # Compute all position encodings
            t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)

            if not torch.isfinite(freqs).all():
                raise ValueError("nonfinite phase in cache")

            # Cache cos and sin
            cos_cached = freqs.cos().to(self.dtype)
            sin_cached = freqs.sin().to(self.dtype)

            # Register as buffers if using nn.Module, otherwise just store
            self.cos_cached = cos_cached
            self.sin_cached = sin_cached

    def get_cached_rope(
        self,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve cached cos/sin for given positions.

        Args:
            position_ids: Position indices (batch, seq_len) or (seq_len,)

        Returns:
            (cos, sin) tensors ready for RoPE application
        """
        # Validate positions
        if position_ids.ndim not in (1, 2) or position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a one- or two-dimensional integer index")
        if position_ids.numel() and position_ids.min().item() < 0:
            with self._lock:
                self.cache_misses += 1
            raise ValueError("Positions must be nonnegative")
        max_pos = position_ids.max().item() if position_ids.numel() else -1
        if max_pos >= self.max_seq_len:
            with self._lock:
                self.cache_misses += 1
            raise ValueError(
                f"Position {max_pos} exceeds max_seq_len {self.max_seq_len}. "
                f"Cache miss - consider extending cache."
            )

        # Retrieve from cache
        with self._lock:
            cos = self.cos_cached[position_ids]  # (batch, seq_len, head_dim // 2) or (seq_len, head_dim // 2)
            sin = self.sin_cached[position_ids]
            if position_ids.numel():
                self.cache_hits += 1

        # Add head dimension if needed
        if cos.dim() == 2:  # (seq_len, head_dim // 2)
            cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim // 2)
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif cos.dim() == 3:  # (batch, seq_len, head_dim // 2)
            cos = cos.unsqueeze(1)  # (batch, 1, seq_len, head_dim // 2)
            sin = sin.unsqueeze(1)

        # Duplicate to full head_dim
        cos = torch.cat([cos, cos], dim=-1)  # (..., head_dim)
        sin = torch.cat([sin, sin], dim=-1)

        return cos, sin

    def apply_cached_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE using cached values.

        Args:
            q: Query (batch, num_heads, seq_len, head_dim)
            k: Key (batch, num_heads, seq_len, head_dim)
            position_ids: Position indices (batch, seq_len)

        Returns:
            (q_rot, k_rot)
        """
        if (q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0]
                or q.shape[2:] != k.shape[2:] or q.size(-1) != self.head_dim
                or not q.is_floating_point() or k.dtype != q.dtype
                or q.device != k.device or q.device != self.cos_cached.device
                or position_ids.device != q.device or position_ids.shape not in (
                    (q.size(2),), (1, q.size(2)), (q.size(0), q.size(2)))):
            raise ValueError("check [batch, heads, time, width] and position axes")
        cos, sin = self.get_cached_rope(position_ids)

        # Apply rotation
        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)

        return q_rot, k_rot

    def warm_cache(self, positions: List[int]):
        """
        Warm cache for specific positions (no-op if already precomputed).

        Args:
            positions: List of position indices to ensure are cached
        """
        # Since we precompute all positions, this is effectively a validation
        if any(type(i) is not int or i < 0 for i in positions):
            raise ValueError("nonnegative integer positions required")
        max_pos = max(positions) if positions else 0
        if max_pos >= self.max_seq_len:
            raise ValueError(
                f"Cannot warm cache for position {max_pos} >= max_seq_len {self.max_seq_len}"
            )
        # Cache already warm for these positions
        return

    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache hit/miss statistics."""
        with self._lock:
            hits, misses = self.cache_hits, self.cache_misses
        total = hits + misses
        return {"cache_hits": hits, "cache_misses": misses, "total_accesses": total,
                "hit_rate": hits / total if total else 0.0}

    def reset_stats(self):
        """Reset cache statistics."""
        with self._lock:
            self.cache_hits = 0
            self.cache_misses = 0

    def get_memory_usage(self) -> int:
        """Get approximate memory usage in bytes."""
        element_size = self.cos_cached.element_size()
        num_elements = self.cos_cached.numel() + self.sin_cached.numel()
        return num_elements * element_size



def compare_tables(*, repeats=6, loops=200, warmup=10):
    """Measure CPU lookup and construction on the same positions, excluding rotation."""
    if any(type(n) is not int or n < 1 for n in (repeats, loops)) or type(warmup) is not int or warmup < 0:
        raise ValueError("invalid benchmark counts")
    cache = RoPECacheManager(64, 2048)
    positions = torch.arange(256).view(2, 128)
    inv = 1. / (10000. ** (torch.arange(0, 64, 2).float() / 64))

    def lookup():
        return cache.get_cached_rope(positions)

    def recompute():
        angles = positions.float().unsqueeze(-1) * inv
        return tuple(torch.cat((x, x), dim=-1).unsqueeze(1)
                     for x in (angles.cos(), angles.sin()))

    torch.testing.assert_close(lookup(), recompute())
    for _ in range(warmup):
        lookup()
        recompute()
    methods = [("lookup", lookup), ("recompute", recompute)]
    samples = {name: [] for name, _ in methods}
    for i in range(repeats):
        for name, method in (methods if i % 2 == 0 else reversed(methods)):
            start = time.perf_counter_ns()
            for _ in range(loops):
                method()
            samples[name].append((time.perf_counter_ns() - start) / (1000 * loops))
    return {name: statistics.median(values) for name, values in samples.items()}

# Example usage
if __name__ == "__main__":
    print("=== RoPE Cache Manager Demo ===\n")

    # Test 1: Basic caching
    print("Test 1: Basic cache usage")
    cache_mgr = RoPECacheManager(head_dim=64, max_seq_len=2048)

    batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
    q = torch.randn(batch, num_heads, seq_len, head_dim)
    k = torch.randn(batch, num_heads, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

    q_rot, k_rot = cache_mgr.apply_cached_rope(q, k, position_ids)

    print(f"Output shapes: q={q_rot.shape}, k={k_rot.shape}")
    stats = cache_mgr.get_cache_stats()
    print(f"Cache stats: {stats}")
    print()

    # Test 2: Cache reuse across batches
    print("Test 2: Cache reuse demonstration")
    cache_mgr2 = RoPECacheManager(head_dim=64, max_seq_len=1024)

    # Process multiple batches
    for i in range(10):
        q_batch = torch.randn(2, 4, 32, 64)
        k_batch = torch.randn(2, 4, 32, 64)
        pos_ids = torch.randint(0, 512, (2, 32))

        q_rot, k_rot = cache_mgr2.apply_cached_rope(q_batch, k_batch, pos_ids)

    stats2 = cache_mgr2.get_cache_stats()
    print(f"After 10 batches: {stats2['total_accesses']} accesses")
    print(f"Hit rate: {stats2['hit_rate']:.2%}")
    print()

    print("Test 3: table preparation, median microseconds per call")
    print(compare_tables())

    # Test 4: Memory usage
    print("Test 4: Memory usage")
    cache_mgr4 = RoPECacheManager(head_dim=128, max_seq_len=8192)

    memory_bytes = cache_mgr4.get_memory_usage()
    memory_mb = memory_bytes / (1024 * 1024)
    print(f"Cache memory usage: {memory_mb:.2f} MiB")
    print(f"For {cache_mgr4.max_seq_len} positions, {cache_mgr4.head_dim} dimensions")

    print("\n=== Demo complete ===")
