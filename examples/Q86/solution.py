"""
Streaming KV Cache with Automatic Eviction

Handles infinite-length sequences with FIFO/LRU/LFU eviction policies.
"""

import torch
from typing import Tuple, Literal, Optional, List, Dict
from dataclasses import dataclass
import time


@dataclass
class TokenMetadata:
    """Metadata for a single token in cache"""
    insert_time: float
    last_access_time: float
    access_count: int
    global_position: int  # Original position in stream


class StreamingKVCache:
    """
    Streaming KV cache with automatic eviction policies.

    Supports FIFO, LRU, and LFU eviction with protected token regions.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        max_tokens: int,
        eviction_policy: Literal['fifo', 'lru', 'lfu'] = 'fifo',
        num_protected_start: int = 0,
        num_protected_end: int = 0,
        dtype: torch.dtype = torch.float16,
        batch_size: int = 1
    ):
        """
        Initialize streaming KV cache.

        Args:
            num_heads: Number of attention heads
            head_dim: Dimension per head
            max_tokens: Maximum cache size in tokens
            eviction_policy: Eviction strategy ('fifo', 'lru', 'lfu')
            num_protected_start: Number of tokens to protect at start
            num_protected_end: Number of tokens to protect at end
            dtype: Data type for cache
            batch_size: Batch size (default 1 for streaming)
        """
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_tokens = max_tokens
        self.eviction_policy = eviction_policy
        self.num_protected_start = num_protected_start
        self.num_protected_end = num_protected_end
        self.dtype = dtype
        self.batch_size = batch_size

        if any(type(n) is not int or n < 1 for n in (num_heads, head_dim, max_tokens, batch_size)):
            raise ValueError("positive integer dimensions required")
        if any(type(n) is not int for n in (num_protected_start, num_protected_end)):
            raise ValueError("protection counts must be integers")
        # Validate protection settings
        if min(num_protected_start,num_protected_end)<0 or eviction_policy not in ("fifo","lru","lfu"):
            raise ValueError("invalid protection or policy")
        if num_protected_start + num_protected_end >= max_tokens:
            raise ValueError(
                f"Protected regions ({num_protected_start} + {num_protected_end}) "
                f"must be less than max_tokens ({max_tokens})"
            )

        # Pre-allocate cache storage
        self.keys = torch.zeros(
            (batch_size, num_heads, max_tokens, head_dim),
            dtype=dtype
        )
        self.values = torch.zeros(
            (batch_size, num_heads, max_tokens, head_dim),
            dtype=dtype
        )

        # Current cache state
        self.current_size = 0  # Number of valid tokens in cache

        # Token metadata (for LRU/LFU)
        self.token_metadata: List[Optional[TokenMetadata]] = [None] * max_tokens

        # Global statistics
        self.total_tokens_processed = 0
        self.total_evictions = 0
        self.token_lifetime_sum = 0  # For average lifetime calculation

        # Time counter (for deterministic ordering)
        self.time_counter = 0
        self.lookup_hits = self.lookup_misses = 0

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor
    ) -> int:
        """
        Append new keys/values to cache, evicting if necessary.

        Args:
            keys: New keys (B, H, S_new, D)
            values: New values (B, H, S_new, D)

        Returns:
            Number of tokens evicted
        """
        B, H, S_new, D = keys.shape
        if (B,H,D)!=(self.batch_size,self.num_heads,self.head_dim) or values.shape!=keys.shape:
            raise ValueError("K/V dimensions must match the configured cache")
        # The incoming prefix may be a view of storage about to be shifted.
        memories = {self.keys.untyped_storage().data_ptr(), self.values.untyped_storage().data_ptr()}
        if keys.untyped_storage().data_ptr() in memories:
            keys = keys.clone()
        if values.untyped_storage().data_ptr() in memories:
            values = values.clone()
        evicted_count = 0

        # Process each new token
        for i in range(S_new):
            # Check if we need to evict
            if self.current_size >= self.max_tokens:
                self.evict_one_token()
                evicted_count += 1

            # Append new token
            pos = self.current_size
            self.keys[:, :, pos, :] = keys[:, :, i, :]
            self.values[:, :, pos, :] = values[:, :, i, :]

            # Initialize metadata
            self.token_metadata[pos] = TokenMetadata(
                insert_time=self.time_counter,
                last_access_time=self.time_counter,
                access_count=1,
                global_position=self.total_tokens_processed
            )

            self.current_size += 1
            self.total_tokens_processed += 1
            self.time_counter += 1

        return evicted_count

    def evict_one_token(self) -> None:
        """
        Evict a single token based on eviction policy.
        """
        evictable = self.get_evictable_tokens()

        if not evictable:
            raise RuntimeError("No evictable tokens available")

        # Select token to evict based on policy
        if self.eviction_policy == 'fifo':
            # Evict oldest unprotected token
            victim_idx = min(evictable, key=lambda i: self.token_metadata[i].insert_time)

        elif self.eviction_policy == 'lru':
            # Evict least recently used
            victim_idx = min(evictable, key=lambda i: (
                self.token_metadata[i].last_access_time,
                self.token_metadata[i].insert_time  # Tiebreaker: FIFO
            ))

        elif self.eviction_policy == 'lfu':
            # Evict least frequently used
            victim_idx = min(evictable, key=lambda i: (
                self.token_metadata[i].access_count,
                self.token_metadata[i].last_access_time,  # Tiebreaker: LRU
                self.token_metadata[i].insert_time  # Second tiebreaker: FIFO
            ))
        else:
            raise ValueError(f"Unknown eviction policy: {self.eviction_policy}")

        # Record lifetime
        lifetime = self.time_counter - self.token_metadata[victim_idx].insert_time
        self.token_lifetime_sum += lifetime

        # Remove token by shifting everything after it left
        if victim_idx < self.current_size - 1:
            # Shift keys and values
            self.keys[:, :, victim_idx:self.current_size-1, :] = \
                self.keys[:, :, victim_idx+1:self.current_size, :].clone()
            self.values[:, :, victim_idx:self.current_size-1, :] = \
                self.values[:, :, victim_idx+1:self.current_size, :].clone()

            # Shift metadata
            for i in range(victim_idx, self.current_size - 1):
                self.token_metadata[i] = self.token_metadata[i + 1]

        # Clear last position
        self.keys[:, :, self.current_size-1, :] = 0
        self.values[:, :, self.current_size-1, :] = 0
        self.token_metadata[self.current_size-1] = None

        self.current_size -= 1
        self.total_evictions += 1

    def get_evictable_tokens(self) -> List[int]:
        """
        Get list of evictable token positions.

        Returns:
            List of positions that can be evicted
        """
        evictable = []

        for i in range(self.current_size):
            if not self.is_protected(i):
                evictable.append(i)

        return evictable

    def is_protected(self, position: int) -> bool:
        """
        Check if a token at given position is protected.

        Args:
            position: Position in cache (0 to current_size-1)

        Returns:
            True if protected, False otherwise
        """
        # Protect first N tokens
        if position < self.num_protected_start:
            return True

        # Protect last M tokens
        if position >= self.current_size - self.num_protected_end:
            return True

        return False

    def mark_access(self, token_positions: List[int]) -> None:
        """
        Mark tokens as accessed (updates LRU/LFU statistics).

        Args:
            token_positions: List of positions to mark as accessed
        """
        for pos in token_positions:
            if 0 <= pos < self.current_size and self.token_metadata[pos] is not None:
                self.token_metadata[pos].last_access_time = self.time_counter
                self.token_metadata[pos].access_count += 1
                self.time_counter += 1

    def lookup_global(self, position: int):
        """Return a snapshot of a previously submitted ID or None after eviction.

        Only explicit requests for global positions enter the hit-rate denominator.
        An out-of-stream ID is a caller error. An absent in-stream ID is a miss.
        """
        if type(position) is not int or not 0 <= position < self.total_tokens_processed:
            raise ValueError("expected a previously submitted stream position")
        for slot in range(self.current_size):
            if self.token_metadata[slot].global_position == position:
                payload = (self.keys[:, :, slot:slot+1].clone(),
                           self.values[:, :, slot:slot+1].clone())
                self.lookup_hits += 1
                self.mark_access([slot])
                return payload
        self.lookup_misses += 1
        return None

    def get_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve current cache contents.

        Returns:
            keys: Cached keys (B, H, current_size, D)
            values: Cached values (B, H, current_size, D)
        """
        if self.current_size == 0:
            # Return empty tensors
            return (
                torch.zeros((self.batch_size, self.num_heads, 0, self.head_dim), dtype=self.dtype),
                torch.zeros((self.batch_size, self.num_heads, 0, self.head_dim), dtype=self.dtype)
            )

        keys = self.keys[:, :, :self.current_size, :]
        values = self.values[:, :, :self.current_size, :]

        return keys, values

    def compute_attention(
        self,
        query: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute attention with automatic access tracking.

        Args:
            query: Query tensor (B, H, S_q, D)
            mask: Boolean visibility (True allows attention) or additive bias (-inf blocks)
                over current cache slots. An accessible slot counts once per call.

        Returns:
            output: Attention output (B, H, S_q, D)
        """
        keys, values = self.get_kv()

        if keys.shape[2] == 0:
            # Empty cache
            return torch.zeros_like(query)

        # Widen the dot product before scaling, even under autocast.
        work = torch.float64 if torch.float64 in (query.dtype, keys.dtype) else torch.float32
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = (query.to(work) @ keys.to(work).transpose(-2, -1)) * (query.size(-1) ** -0.5)

        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask

        # Softmax must see finite input on empty rows, also during backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        weights = scores.masked_fill(blocked, 0.).softmax(dim=-1).masked_fill(blocked, 0.)
        output = (weights @ values.to(weights.dtype)).to(query.dtype)

        if self.eviction_policy in ('lru', 'lfu'):
            # Count visibility across all batches, heads and queries. A finite
            # score may underflow to zero weight without being masked.
            visible = torch.isfinite(scores).any(dim=(0, 1, 2))
            self.mark_access(visible.nonzero(as_tuple=True)[0].tolist())

        return output

    def get_statistics(self) -> Dict[str, any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with statistics
        """
        avg_lifetime = (
            self.token_lifetime_sum / self.total_evictions
            if self.total_evictions > 0
            else 0
        )

        requested = self.lookup_hits + self.lookup_misses
        stats = {
            'lookup_hits': self.lookup_hits,
            'lookup_misses': self.lookup_misses,
            'hit_rate': self.lookup_hits / requested if requested else None,
            'total_tokens_processed': self.total_tokens_processed,
            'total_evictions': self.total_evictions,
            'current_size': self.current_size,
            'max_tokens': self.max_tokens,
            'avg_token_lifetime': avg_lifetime,
            'cache_utilization': self.current_size / self.max_tokens if self.max_tokens > 0 else 0,
            'eviction_policy': self.eviction_policy,
            'num_protected_start': self.num_protected_start,
            'num_protected_end': self.num_protected_end
        }

        return stats

    def reset(self) -> None:
        """Reset cache to empty state."""
        self.keys.zero_()
        self.values.zero_()
        self.current_size = 0
        self.token_metadata = [None] * self.max_tokens
        self.total_tokens_processed = 0
        self.total_evictions = 0
        self.token_lifetime_sum = 0
        self.time_counter = 0
        self.lookup_hits = self.lookup_misses = 0


def create_streaming_kv_cache(
    num_heads: int,
    head_dim: int,
    max_tokens: int,
    eviction_policy: Literal['fifo', 'lru', 'lfu'] = 'fifo',
    num_protected_start: int = 0,
    num_protected_end: int = 0,
    dtype: torch.dtype = torch.float16,
    batch_size: int = 1
) -> StreamingKVCache:
    """
    Factory function to create streaming KV cache.

    Args:
        num_heads: Number of attention heads
        head_dim: Dimension per head
        max_tokens: Maximum cache size
        eviction_policy: Eviction strategy
        num_protected_start: Tokens to protect at start
        num_protected_end: Tokens to protect at end
        dtype: Data type
        batch_size: Batch size

    Returns:
        Initialized StreamingKVCache
    """
    return StreamingKVCache(
        num_heads=num_heads,
        head_dim=head_dim,
        max_tokens=max_tokens,
        eviction_policy=eviction_policy,
        num_protected_start=num_protected_start,
        num_protected_end=num_protected_end,
        dtype=dtype,
        batch_size=batch_size
    )
