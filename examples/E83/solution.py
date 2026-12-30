"""KV Cache Compression with Lossy Techniques"""

import math
import torch
from typing import Literal, Optional, Dict, Tuple


def _attention_scores(query, keys):
    """Use the same scoring precision for pruning and attention."""
    work = torch.float64 if torch.float64 in (query.dtype, keys.dtype) else torch.float32
    with torch.autocast(device_type=query.device.type, enabled=False):
        return (query.to(work) @ keys.to(work).transpose(-2, -1)) * (query.size(-1) ** -0.5)


def _check_calibration(sample, keys):
    """Never allow implicit batch or head broadcasting during calibration."""
    if (not isinstance(sample, torch.Tensor) or sample.ndim != 4
            or sample.shape[:2] != keys.shape[:2] or sample.size(-1) != keys.size(-1)
            or not sample.size(2) or sample.device != keys.device or sample.dtype != keys.dtype):
        raise ValueError("invalid calibration queries")


class CompressedKVCache:
    """KV cache with lossy compression (pruning, low-rank)."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        max_tokens: int,
        dtype: torch.dtype = torch.float16
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_tokens = max_tokens
        self.dtype = dtype

        # Storage
        self.keys: Optional[torch.Tensor] = None
        self.values: Optional[torch.Tensor] = None
        self.current_size = 0

        # Compression state
        self.compression_method = None
        self.compression_params = {}
        self.original_size = 0
        self.quality_rmse = None
        self.max_abs_per_head = None

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        method: Literal['none', 'prune', 'low_rank', 'hybrid'] = 'none',
        **kwargs
    ) -> None:
        """Append with optional compression"""
        if keys.ndim != 4 or values.shape != keys.shape:
            raise ValueError("keys and values require matching B,H,S,D")
        B, H, S, D = keys.shape
        if H != self.num_heads or D != self.head_dim or not keys.is_floating_point() or not values.is_floating_point():
            raise ValueError("incompatible shape or dtype")
        if method not in ('none', 'prune', 'low_rank', 'hybrid'):
            raise ValueError("unknown compression method")
        if method in ('low_rank', 'hybrid'):
            rank = kwargs.get('rank',16)
            if type(rank) is not int or rank < 1:
                raise ValueError("rank must be a positive integer")
        if method in ('prune','hybrid'):
            threshold = kwargs.get('importance_threshold' if method=='prune' else 'prune_ratio',0.01)
            if type(threshold) not in (float,int) or not -math.inf < threshold < math.inf:
                raise ValueError("threshold must be finite")
        recent = kwargs.get('keep_recent',10)
        if method in ('prune','hybrid') and (type(recent) is not int or recent < 0):
            raise ValueError("keep_recent must be a nonnegative integer")

        if self.current_size + S > self.max_tokens:
            raise ValueError("cache capacity exceeded")
        if keys.dtype!=values.dtype or keys.device!=values.device:
            raise ValueError("incompatible key and value types")
        if self.keys is not None and (self.keys.size(0)!=B or self.keys.dtype!=keys.dtype or self.keys.device!=keys.device):
            raise ValueError("mismatched batch, device or dtype")
        sample=kwargs.get('queries')
        if sample is not None:
            _check_calibration(sample, keys)
        self.quality_rmse = None
        self.max_abs_per_head = None
        if self.keys is None:
            self.keys = keys.clone()
            self.values = values.clone()
        else:
            self.keys = torch.cat([self.keys, keys], dim=2)
            self.values = torch.cat([self.values, values], dim=2)

        self.current_size = self.keys.shape[2]
        self.original_size = self.current_size

        # Apply compression
        if method == 'prune':
            self._prune_tokens(
                kwargs.get('importance_threshold', 0.01),
                kwargs.get('keep_recent', 10), sample
            )
        elif method == 'low_rank':
            self._low_rank_compress(kwargs.get('rank', 16))
        elif method == 'hybrid':
            self._prune_tokens(kwargs.get('prune_ratio', 0.5), kwargs.get('keep_recent', 10), sample)
            self._low_rank_compress(kwargs.get('rank', 16))

        self.compression_method = method
        self.compression_params = kwargs

    def append_incremental(self, keys, values, queries, *, threshold, keep_recent,
                           max_error):
        """Prune only a new chunk. Score the resulting full context before commit.

        The threshold is local to this chunk. Quality is compared with the existing
        retained prefix plus the uncompressed chunk. No past token is rescored
        for pruning. The quality check still reads the prefix.
        """
        if (type(max_error) not in (float, int) or not math.isfinite(max_error)
                or max_error < 0 or queries is None or keys.ndim != 4
                or not keys.size(0) or not keys.size(2)):
            raise ValueError("expected a nonempty chunk, queries and finite error budget")
        old = self.current_size
        # Stage independently so validation or a failed quality check cannot alter self.
        staged = CompressedKVCache(self.num_heads, self.head_dim, self.max_tokens, self.dtype)
        if self.keys is not None:
            staged.keys, staged.values, staged.current_size = self.keys, self.values, old
        staged.append(keys, values, queries=queries)
        baseline = staged.compute_attention(queries)
        chunk = CompressedKVCache(self.num_heads, self.head_dim, self.max_tokens, self.dtype)
        chunk.append(keys, values, method="prune", queries=queries, keep_recent=keep_recent,
                     importance_threshold=threshold)
        saved = keys.size(2) - chunk.current_size
        if saved:
            staged.keys = torch.cat((staged.keys[:, :, :old], chunk.keys), dim=2)
            staged.values = torch.cat((staged.values[:, :, :old], chunk.values), dim=2)
            staged.current_size -= saved
        staged.measure_quality(baseline, queries)
        error = max(staged.max_abs_per_head)
        if not math.isfinite(error) or error > max_error:
            return {"committed": False, "max_abs_error": error, "dropped": 0}
        self.keys, self.values = staged.keys, staged.values
        self.original_size, self.current_size = staged.original_size, staged.current_size
        self.quality_rmse, self.max_abs_per_head = staged.quality_rmse, staged.max_abs_per_head
        self.compression_method = "incremental"
        self.compression_params = {"threshold": threshold, "keep_recent": keep_recent}
        return {"committed": True, "max_abs_error": error, "dropped": saved}

    def _prune_tokens(self, threshold: float, keep_recent: int, queries=None) -> None:
        """Remove unimportant tokens"""
        if self.current_size <= keep_recent:
            return

        if queries is None:
            # No attention weights are available. Explicitly use the norm proxy.
            importance = torch.norm(self.keys, dim=-1).mean(dim=(0,1))
        else:
            scores = _attention_scores(queries, self.keys)
            importance = scores.softmax(-1).mean(dim=(0,1,2))

        # Protect recent tokens
        if keep_recent:
            importance[-keep_recent:] = float('inf')

        # Keep tokens above threshold
        keep_mask = importance > threshold
        if keep_recent:
            keep_mask[-keep_recent:]=True
        keep_indices = torch.where(keep_mask)[0]

        if len(keep_indices) < self.current_size:
            self.keys = self.keys[:, :, keep_indices, :]
            self.values = self.values[:, :, keep_indices, :]
            self.current_size = self.keys.shape[2]

    def _low_rank_compress(self, rank: int) -> None:
        """Batched truncated SVD. Reconstruct dense tensors in their original layout."""
        if rank < 1:
            raise ValueError("rank must be positive")
        if rank >= min(self.keys.shape[-2:]):
            return

        def reconstruct(x):
            # torch.linalg.svd returns Vh directly. Both leading axes are batch axes.
            work = x.float() if x.dtype in (torch.float16,torch.bfloat16) else x
            u, sigma, vh = torch.linalg.svd(work, full_matrices=False)
            reduced = u[..., :rank] * sigma[..., None, :rank]
            return (reduced @ vh[..., :rank, :]).to(x.dtype)

        self.keys, self.values = reconstruct(self.keys), reconstruct(self.values)

    def get_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve decompressed KV"""
        if self.keys is None:
            return (
                torch.zeros((1, self.num_heads, 0, self.head_dim), dtype=self.dtype),
                torch.zeros((1, self.num_heads, 0, self.head_dim), dtype=self.dtype)
            )
        return self.keys, self.values

    def compute_attention(
        self,
        query: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Attend to retained slots. Boolean True allows attention, additive -inf blocks."""
        keys, values = self.get_kv()

        if keys.shape[2] == 0:
            return torch.zeros_like(query)

        scores = _attention_scores(query, keys)

        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask

        # Softmax must see finite input on empty rows, also during backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        weights = scores.masked_fill(blocked, 0.).softmax(dim=-1).masked_fill(blocked, 0.)
        output = (weights @ values.to(weights.dtype)).to(query.dtype)

        return output

    def measure_quality(self, baseline_output, queries):
        """Root mean square deviation on queries used for the baseline."""
        if self.keys is not None:
            _check_calibration(queries, self.keys)
        actual=self.compute_attention(queries)
        if baseline_output.shape!=actual.shape or not actual.numel():
            raise ValueError("baseline must have matching, nonempty shape")
        difference = (actual.double() - baseline_output.double()).abs()
        self.quality_rmse = difference.square().mean().sqrt().item()
        self.max_abs_per_head = difference.amax(dim=(0,2,3)).tolist()
        return self.quality_rmse

    def get_compression_stats(self) -> Dict:
        """Get compression statistics"""
        if self.original_size == 0:
            return {'compression_ratio': 1.0, 'payload_bytes': 0, 'max_abs_per_head': None}

        compressed_size = self.current_size if self.keys is not None else 0
        ratio = self.original_size / max(compressed_size, 1)

        return {
            'compression_ratio': ratio,
            'quality_rmse': self.quality_rmse,
            'max_abs_per_head': self.max_abs_per_head,
            'payload_bytes': sum(t.numel() * t.element_size() for t in (self.keys, self.values)),
            'original_tokens': self.original_size,
            'compressed_tokens': compressed_size,
            'method': self.compression_method
        }

    def auto_compress(
        self,
        target_ratio: float,
        max_quality_loss: float,
        queries: Optional[torch.Tensor] = None
    ) -> Dict:
        """Commit only when the measured absolute attention error meets the bound."""
        if (not math.isfinite(target_ratio) or target_ratio < 1
                or not math.isfinite(max_quality_loss) or max_quality_loss < 0):
            raise ValueError("invalid target")
        unchanged = {"best_ratio": 1.0, "params": None}
        if self.current_size == 0 or queries is None:
            return unchanged  # no samples to validate a lossy update
        _check_calibration(queries, self.keys)
        before = self.compute_attention(queries)
        if not before.numel():
            return unchanged
        old = self.keys, self.values, self.current_size
        try:
            for threshold in [0.001, 0.01, 0.05, 0.1]:
                self.keys, self.values, self.current_size = old
                self._prune_tokens(threshold, keep_recent=10, queries=queries)
                ratio = old[2] / max(1,self.current_size)
                if self.current_size == old[2] or ratio < target_ratio:
                    continue
                error = (self.compute_attention(queries).double() - before.double()).abs().max().item()
                if error <= max_quality_loss:
                    self.measure_quality(before,queries)
                    self.compression_method = "prune"
                    self.compression_params = {"threshold": threshold}
                    self.original_size = old[2]
                    old = self.keys, self.values, self.current_size
                    return {"best_ratio": ratio, "params": self.compression_params}
            return unchanged
        finally:
            self.keys, self.values, self.current_size = old


def create_compressed_kv_cache(
    num_heads: int,
    head_dim: int,
    max_tokens: int,
    dtype: torch.dtype = torch.float16
) -> CompressedKVCache:
    """Factory function"""
    return CompressedKVCache(num_heads, head_dim, max_tokens, dtype)
