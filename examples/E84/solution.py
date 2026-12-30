"""Sparse KV storage for causal attention. Adapted from JonnesLin/mle-leetcode,
Q89, © 2026 MLE-Leetcode Contributors, CC BY-SA 4.0.
Each position is stored once. A position argument is an inclusive, zero-based
query index. Historical queries need a replay if local entries were evicted.
"""
from collections import deque
from typing import Optional, Tuple
import torch


class SparseKVCache:
    def __init__(self, num_heads: int, head_dim: int, local_window: int = 64,
                 num_global_tokens: int = 10, stride: Optional[int] = 50,
                 max_seq_len: int = 4096, dtype: torch.dtype = torch.float16):
        if any(type(n) is not int or n < 1 for n in (num_heads, head_dim, max_seq_len)):
            raise ValueError("positive head dimensions and capacity required")
        if not dtype.is_floating_point:
            raise TypeError("floating-point storage required")
        self.num_heads, self.head_dim = num_heads, head_dim
        self.max_seq_len = max_seq_len  # Maximum resident positions, not stream length.
        self.dtype = dtype             # Empty-cache default. Input dtype is preserved.
        self._rows = {}
        self._older = deque()
        self.total_tokens_seen = self.current_position = 0
        self.set_pattern(local_window, num_global_tokens, stride)

    def set_pattern(self, local_window, global_tokens, stride):
        """Configure before writing. Global entries can be a count or explicit IDs.
        Set stride=None to disable strided sampling.
        """
        if self.total_tokens_seen:
            raise ValueError("rebuild the cache to change a nonempty pattern")
        if type(local_window) is not int or local_window < 1:
            raise ValueError("window must be a positive integer")
        if stride is not None and (type(stride) is not int or stride < 1):
            raise ValueError("stride must be positive or None")
        if type(global_tokens) is int:
            if not 0 <= global_tokens <= self.max_seq_len:
                raise ValueError("bad global count")
            global_tokens = range(global_tokens)
        ids = frozenset(global_tokens)
        if any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("expected nonnegative global positions")
        if len(ids) + local_window > self.max_seq_len:
            raise ValueError("capacity must cover global and local entries")
        self._global = ids
        self.num_global_tokens = len(ids)
        self.local_window, self.stride = local_window, stride

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        if (keys.ndim != 4 or keys.shape != values.shape or
                keys.shape[1::2] != (self.num_heads, self.head_dim) or
                keys.dtype != values.dtype or keys.device != values.device or
                not keys.is_floating_point() or keys.shape[0] == 0):
            raise ValueError("expected matching floating K/V in [batch, heads, tokens, dim]")
        if self._rows:
            previous = next(iter(self._rows.values()))[0]
            if (keys.shape[0], keys.dtype, keys.device) != (
                    previous.shape[0], previous.dtype, previous.device):
                raise ValueError("batch size, dtype or device changed")
        for j in range(keys.shape[2]):
            pos = self.total_tokens_seen
            old = pos - self.local_window
            # The item leaving the window may still belong to another class.
            if old >= 0 and old not in self._global:
                if self.stride and old % self.stride == 0:
                    self._older.append(old)
                else:
                    del self._rows[old]
            # Clone the slices to avoid retaining entire input storage via views.
            self._rows[pos] = tuple(x[:, :, j:j+1].clone() for x in (keys, values))
            if len(self._rows) > self.max_seq_len:
                del self._rows[self._older.popleft()]
            self.total_tokens_seen += 1
        self.current_position = self.total_tokens_seen

    @property
    def strided_positions(self):
        return [i for i in self._rows
                if self.stride and i % self.stride == 0 and i not in self._global]

    @property
    def strided_keys(self):
        return [self._rows[i][0] for i in self.strided_positions]

    @property
    def strided_values(self):
        return [self._rows[i][1] for i in self.strided_positions]

    def _view(self, component, global_only):
        start = self.total_tokens_seen - self.local_window
        ids = [i for i in self._rows if (i in self._global if global_only else i >= start)]
        return torch.cat([self._rows[i][component] for i in ids], 2) if ids else None

    global_keys = property(lambda self: self._view(0, True))
    global_values = property(lambda self: self._view(1, True))
    local_keys = property(lambda self: self._view(0, False))
    local_values = property(lambda self: self._view(1, False))

    def _positions(self, pos):
        start = max(0, pos + 1 - self.local_window)
        keep = set(range(start, pos + 1))
        keep.update(i for i in self._global if i <= pos)
        if self.stride:
            for i in range((start - 1) // self.stride * self.stride, -1, -self.stride):
                if len(keep) == self.max_seq_len:
                    break
                keep.add(i)
        return sorted(keep)

    def get_sparse_kv(self, position: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if position is None:
            ids = list(self._rows)
        else:
            if type(position) is not int or not 0 <= position < self.total_tokens_seen:
                raise ValueError("invalid query position")
            ids = self._positions(position)
            if any(i not in self._rows for i in ids):
                raise ValueError("evicted context, replay required")
        if not ids:
            empty = torch.empty((1, self.num_heads, 0, self.head_dim), dtype=self.dtype)
            return empty, empty.clone()
        return tuple(torch.cat([self._rows[i][component] for i in ids], 2)
                     for component in (0, 1))

    def compute_sparse_attention(self, query: torch.Tensor,
                                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Each query attends to the current cache. Additive masks can use
        sparse columns or the original dense columns. Boolean True means visible.
        """
        k, v = self.get_sparse_kv()
        if k.shape[2] == 0:
            return torch.zeros_like(query)
        if (query.ndim != 4 or query.shape[:2] != k.shape[:2] or
                query.shape[-1] != self.head_dim or query.device != k.device or
                not query.is_floating_point()):
            raise ValueError("incompatible query")
        dtype = torch.float64 if torch.float64 in (query.dtype, k.dtype) else torch.float32
        scores = query.to(dtype) @ k.to(dtype).transpose(-1, -2) * self.head_dim ** -0.5
        if mask is not None:
            mask = mask.to(query.device)
            if mask.ndim and mask.shape[-1] == self.total_tokens_seen:
                mask = mask[..., list(self._rows)]
            if mask.dtype != torch.bool and not mask.is_floating_point():
                raise ValueError("expected a boolean mask or floating bias")
            try:
                mask = torch.broadcast_to(mask, scores.shape)
            except RuntimeError as exc:
                raise ValueError("incompatible mask") from exc
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask.to(dtype)
        empty = scores.isneginf().all(-1, keepdim=True)
        prob = scores.masked_fill(empty, 0.).softmax(-1).masked_fill(empty, 0.)
        return (prob @ v.to(dtype)).to(query.dtype)

    def num_stored_tokens(self) -> int:
        return len(self._rows)

    def get_memory_savings(self) -> float:
        """Fraction of dense payload positions saved. Excludes container overhead."""
        return 1 - len(self._rows) / self.total_tokens_seen if self.total_tokens_seen else 0.

    def get_attention_mask(self, seq_len=None) -> torch.Tensor:
        """Dense reference for testing only. Requires quadratic memory."""
        if seq_len is None:
            seq_len = self.total_tokens_seen
        if type(seq_len) is not int or seq_len < 0:
            raise ValueError("invalid sequence length")
        mask = torch.full((seq_len, seq_len), -torch.inf)
        for pos in range(seq_len):
            mask[pos, self._positions(pos)] = 0
        return mask


def create_sparse_kv_cache(num_heads, head_dim, local_window=64, num_global_tokens=10,
                           stride=50, max_seq_len=4096, dtype=torch.float16):
    return SparseKVCache(num_heads, head_dim, local_window, num_global_tokens,
                         stride, max_seq_len, dtype)

