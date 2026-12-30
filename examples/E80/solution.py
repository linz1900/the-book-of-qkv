"""
Multi-Layer KV Cache Manager Implementation

Coordinates cache allocation across transformer layers with global memory budget.
"""

import torch
from typing import Tuple, Literal, Optional, Dict
from dataclasses import dataclass


@dataclass
class LayerCache:
    """Cache storage for a single layer"""
    keys: torch.Tensor  # (B, H, S, D)
    values: torch.Tensor  # (B, H, S, D)
    current_seq_len: int
    max_seq_len: int
    access_count: int = 0
    eviction_count: int = 0


class MultiLayerKVCacheManager:
    """
    Memory-efficient KV cache manager with global budget constraint.

    Manages cache allocation across multiple transformer layers with automatic
    eviction and adaptive memory distribution.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        memory_budget_gb: float,
        allocation_policy: Literal['uniform', 'adaptive', 'priority'] = 'uniform',
        dtype: torch.dtype = torch.float16,
        batch_size: int = 1
    ):
        """
        Initialize multi-layer cache manager.

        Args:
            num_layers: Number of transformer layers
            num_heads: Number of attention heads per layer
            head_dim: Dimension per head
            memory_budget_gb: Total memory budget in GB
            allocation_policy: Memory allocation strategy
            dtype: Data type for cache storage
            batch_size: Batch size
        """
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.memory_budget_gb = memory_budget_gb
        self.allocation_policy = allocation_policy
        self.dtype = dtype
        self.batch_size = batch_size

        # Calculate bytes per element
        self.bytes_per_element = torch.empty((),dtype=dtype).element_size()

        # Calculate memory per token per layer (keys + values)
        self.bytes_per_token_per_layer = (
            2 * batch_size * num_heads * head_dim * self.bytes_per_element
        )

        # Convert budget to bytes
        self.memory_budget_bytes = int(memory_budget_gb * 1024 ** 3)

        # Calculate maximum tokens across all layers
        self.total_max_tokens = self.memory_budget_bytes // self.bytes_per_token_per_layer

        # Check minimum viability
        if self.total_max_tokens < num_layers:
            raise ValueError(
                f"Memory budget too small: need at least {num_layers} tokens "
                f"(1 per layer), but can only fit {self.total_max_tokens}"
            )

        # Initialize per-layer quotas
        self.layer_quotas = self._initialize_quotas()

        # Storage for layer caches
        self.caches: Dict[int, LayerCache] = {}

        # Statistics
        self.total_accesses = 0
        self.total_evictions = 0
        self.rebalance_count = 0

    def _initialize_quotas(self) -> Dict[int, int]:
        """
        Initialize per-layer token quotas based on allocation policy.

        Returns:
            Dictionary mapping layer_idx -> max_tokens
        """
        quotas = {}

        if self.allocation_policy == 'uniform':
            # Equal distribution
            tokens_per_layer = self.total_max_tokens // self.num_layers
            for layer_idx in range(self.num_layers):
                quotas[layer_idx] = tokens_per_layer

        elif self.allocation_policy == 'priority':
            # Middle layers get more quota (they're typically more important)
            priorities = []
            for layer_idx in range(self.num_layers):
                # Priority peaks at middle layers
                priority = 1.0 - abs(layer_idx - self.num_layers / 2) / (self.num_layers / 2)
                priorities.append(1.0 + priority)  # Range [1.0, 2.0]

            # Reserve one token per layer before sharing the remaining budget.
            budget = self.total_max_tokens-self.num_layers
            quotas={i:1+int(budget*w/sum(priorities)) for i,w in enumerate(priorities)}

        elif self.allocation_policy == 'adaptive':
            # Start with uniform, will adapt based on usage
            tokens_per_layer = self.total_max_tokens // self.num_layers
            for layer_idx in range(self.num_layers):
                quotas[layer_idx] = tokens_per_layer

        else:
            raise ValueError(f"Unknown allocation policy: {self.allocation_policy}")

        return quotas

    def allocate_layer(self, layer_idx: int) -> None:
        """
        Allocate memory for a layer.

        Args:
            layer_idx: Layer index
        """
        if layer_idx in self.caches:
            return  # Already allocated

        max_tokens = self.layer_quotas[layer_idx]

        # Pre-allocate tensors
        shape = (self.batch_size, self.num_heads, max_tokens, self.head_dim)
        keys = torch.zeros(shape, dtype=self.dtype)
        values = torch.zeros(shape, dtype=self.dtype)

        self.caches[layer_idx] = LayerCache(
            keys=keys,
            values=values,
            current_seq_len=0,
            max_seq_len=max_tokens
        )

    def append(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor
    ) -> bool:
        """
        Append new keys/values to layer cache.

        Args:
            layer_idx: Layer index
            keys: New keys (B, H, S_new, D)
            values: New values (B, H, S_new, D)

        Returns:
            False if the incoming block exceeded the pre-rebalance quota.
            Later rebalancing can evict more items even when this returns True.
        """
        if type(layer_idx) is not int or not 0 <= layer_idx < self.num_layers or keys.shape!=values.shape or keys.ndim!=4 or keys.shape[:2]!=(self.batch_size,self.num_heads) or keys.size(-1)!=self.head_dim:
            raise ValueError("invalid layer or K/V shape")
        if type(layer_idx) is not int or layer_idx not in self.caches:
            self.allocate_layer(layer_idx)

        cache = self.caches[layer_idx]
        # The incoming prefix may be a view of storage about to be shifted.
        memories = {cache.keys.untyped_storage().data_ptr(), cache.values.untyped_storage().data_ptr()}
        if keys.untyped_storage().data_ptr() in memories:
            keys = keys.clone()
        if values.untyped_storage().data_ptr() in memories:
            values = values.clone()
        B, H, S_new, D = keys.shape

        # Update statistics
        cache.access_count += 1
        self.total_accesses += 1

        # Check if we need to evict
        needed_tokens = cache.current_seq_len + S_new
        evicted = False

        if needed_tokens > cache.max_seq_len:
            evicted = True
            dropped = needed_tokens-cache.max_seq_len
            if S_new >= cache.max_seq_len:
                # An oversized incoming block can displace the whole previous window.
                keys = keys[:,:,-cache.max_seq_len:,:]
                values = values[:,:,-cache.max_seq_len:,:]
                S_new = cache.max_seq_len
                cache.current_seq_len = 0
                self.total_evictions += dropped
                cache.eviction_count += dropped
            else:
                self.evict_tokens(layer_idx,dropped)

        cache = self.caches[layer_idx]  # Refresh after potential eviction
        start_idx = cache.current_seq_len
        end_idx = start_idx + S_new

        cache.keys[:, :, start_idx:end_idx, :] = keys
        cache.values[:, :, start_idx:end_idx, :] = values
        cache.current_seq_len = end_idx

        # Adaptive rebalancing
        if self.allocation_policy == 'adaptive' and self.total_accesses % 100 == 0:
            self.rebalance_memory()

        return not evicted

    def get_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve cached keys and values for a layer.

        Args:
            layer_idx: Layer index

        Returns:
            keys: Cached keys (B, H, S, D)
            values: Cached values (B, H, S, D)
        """
        if type(layer_idx) is not int or layer_idx not in self.caches:
            raise ValueError(f"Layer {layer_idx} not allocated")

        cache = self.caches[layer_idx]
        cache.access_count += 1
        self.total_accesses += 1

        # Return only the valid sequence
        if self.allocation_policy == "adaptive" and self.total_accesses % 100 == 0:
            self.rebalance_memory()
        keys = cache.keys[:, :, :cache.current_seq_len, :]
        values = cache.values[:, :, :cache.current_seq_len, :]

        return keys, values

    def evict_tokens(self, layer_idx: int, num_tokens: int) -> None:
        """
        Evict oldest tokens from layer cache.

        Args:
            layer_idx: Layer index
            num_tokens: Number of tokens to evict
        """
        if type(layer_idx) is not int or layer_idx not in self.caches:
            raise ValueError(f"Layer {layer_idx} not allocated")

        cache = self.caches[layer_idx]

        # Ensure we keep at least 1 token
        num_tokens = min(num_tokens, cache.current_seq_len - 1)
        if num_tokens <= 0:
            return

        # Shift remaining tokens to the left
        remaining_tokens = cache.current_seq_len - num_tokens
        cache.keys[:, :, :remaining_tokens, :] = cache.keys[:, :, num_tokens:cache.current_seq_len, :].clone()
        cache.values[:, :, :remaining_tokens, :] = cache.values[:, :, num_tokens:cache.current_seq_len, :].clone()

        # Zero out the freed space
        cache.keys[:, :, remaining_tokens:cache.current_seq_len, :] = 0
        cache.values[:, :, remaining_tokens:cache.current_seq_len, :] = 0

        cache.current_seq_len = remaining_tokens
        cache.eviction_count += num_tokens
        self.total_evictions += num_tokens

    def get_memory_usage(self) -> float:
        """
        Calculate current memory usage in GB.

        Returns:
            Memory usage in GB
        """
        total_tokens = sum(
            cache.current_seq_len for cache in self.caches.values()
        )
        total_bytes = total_tokens * self.bytes_per_token_per_layer
        return total_bytes / (1024 ** 3)

    def get_available_memory(self) -> float:
        """
        Calculate available memory in GB.

        Returns:
            Available memory in GB
        """
        used_gb = self.get_memory_usage()
        return self.memory_budget_gb - used_gb

    def clear_layer(self, layer_idx: int) -> None:
        """
        Clear and free memory for a layer.

        Args:
            layer_idx: Layer index
        """
        if type(layer_idx) is not int or not 0 <= layer_idx < self.num_layers:
            raise ValueError("invalid layer")
        if layer_idx in self.caches:
            del self.caches[layer_idx]

    def rebalance_memory(self) -> None:
        """
        Redistribute memory quotas based on access patterns (adaptive policy only).
        """
        if self.allocation_policy != 'adaptive':
            return

        if not self.caches:
            return

        # Calculate access frequencies
        total_accesses = sum(cache.access_count for cache in self.caches.values())
        if total_accesses == 0:
            return

        # Keep a slot for every layer, even those not yet allocated.
        spare = self.total_max_tokens-self.num_layers
        new_quotas={i:1+spare*c.access_count//total_accesses for i,c in self.caches.items()}

        # Update quotas and resize caches if needed
        for layer_idx, new_quota in new_quotas.items():
            old_quota = self.layer_quotas[layer_idx]

            if new_quota != old_quota:
                self.layer_quotas[layer_idx] = new_quota

                # Resize cache if necessary
                if layer_idx in self.caches:
                    cache = self.caches[layer_idx]

                    if new_quota < cache.current_seq_len:
                        # Need to evict
                        tokens_to_evict = cache.current_seq_len - new_quota
                        self.evict_tokens(layer_idx, tokens_to_evict)

                    # Reallocate with new size
                    shape = (self.batch_size, self.num_heads, new_quota, self.head_dim)
                    new_keys = torch.zeros(shape, dtype=self.dtype)
                    new_values = torch.zeros(shape, dtype=self.dtype)

                    # Copy existing data
                    seq_len = min(cache.current_seq_len, new_quota)
                    new_keys[:, :, :seq_len, :] = cache.keys[:, :, :seq_len, :]
                    new_values[:, :, :seq_len, :] = cache.values[:, :, :seq_len, :]

                    cache.keys = new_keys
                    cache.values = new_values
                    cache.max_seq_len = new_quota

        # Ensure unallocated layers get quotas
        for layer_idx in range(self.num_layers):
            if layer_idx not in new_quotas:
                # Assign minimum quota
                self.layer_quotas[layer_idx] = 1

        self.rebalance_count += 1

    def get_statistics(self) -> Dict[str, any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_accesses': self.total_accesses,
            'total_evictions': self.total_evictions,
            'rebalance_count': self.rebalance_count,
            'memory_usage_gb': self.get_memory_usage(),
            'memory_budget_gb': self.memory_budget_gb,
            'memory_efficiency': self.get_memory_usage() / self.memory_budget_gb if self.memory_budget_gb > 0 else 0,
            'num_allocated_layers': len(self.caches),
            'layer_stats': {}
        }

        for layer_idx, cache in self.caches.items():
            stats['layer_stats'][layer_idx] = {
                'current_seq_len': cache.current_seq_len,
                'max_seq_len': cache.max_seq_len,
                'access_count': cache.access_count,
                'eviction_count': cache.eviction_count,
                'utilization': cache.current_seq_len / cache.max_seq_len if cache.max_seq_len > 0 else 0
            }

        return stats

    def get_layer_quota(self, layer_idx: int) -> int:
        """
        Get current token quota for a layer.

        Args:
            layer_idx: Layer index

        Returns:
            Maximum tokens for layer
        """
        return self.layer_quotas.get(layer_idx, 0)


def create_multi_layer_cache_manager(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    memory_budget_gb: float,
    allocation_policy: Literal['uniform', 'adaptive', 'priority'] = 'uniform',
    dtype: torch.dtype = torch.float16,
    batch_size: int = 1
) -> MultiLayerKVCacheManager:
    """
    Factory function to create multi-layer cache manager.

    Args:
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        head_dim: Dimension per head
        memory_budget_gb: Total memory budget in GB
        allocation_policy: Memory allocation strategy
        dtype: Data type for cache
        batch_size: Batch size

    Returns:
        Initialized MultiLayerKVCacheManager
    """
    return MultiLayerKVCacheManager(
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        memory_budget_gb=memory_budget_gb,
        allocation_policy=allocation_policy,
        dtype=dtype,
        batch_size=batch_size
    )
