"""Q31 · RoPE. Adapted from JonnesLin/mle-leetcode, CC BY-SA 4.0.

One complete sequence per call. The configured capacity is only a bound.
The entire long sequence uses the same effective frequency vector.
"""
import math
from decimal import Decimal
import torch


class RoPEWithScaling:
    def __init__(self, dim, max_seq_len, base=10000.0, scaling_strategy="linear",
                 scaling_factor=1.0, device=None):
        if type(dim) is not int or not 2 <= dim <= 8192 or dim % 2:
            raise ValueError("dim must be even and in [2,8192]")
        if type(max_seq_len) is not int or not 1 <= max_seq_len <= 32768:
            raise ValueError("the original window must be in [1,32768]")
        if not math.isfinite(base) or not 1 <= base <= torch.finfo(torch.float32).max:
            raise ValueError("expected a finite base >= 1 representable in FP32")
        if not 1 <= scaling_factor <= 100:
            raise ValueError("extension factor must be in [1,100]")
        if scaling_strategy not in ("linear", "dynamic", "ntk"):
            raise ValueError("unknown strategy")
        if scaling_strategy == "ntk" and dim == 2:
            raise ValueError("the NTK exponent d/(d-2) is undefined at d=2")
        self.dim = dim
        self.base = float(base)
        self.original_max_seq_len = max_seq_len
        self.scaling_factor = float(scaling_factor)
        self.max_cached_seq_len = math.floor(max_seq_len * Decimal(str(self.scaling_factor)))
        self.scaling_strategy = scaling_strategy
        self.device = torch.device(device or "cpu")
        self._last = None

    def _compute_inv_freq(self, seq_len):
        base, scale = self.base, 1.0
        if seq_len > self.original_max_seq_len:
            if self.scaling_strategy == "dynamic":
                scale = seq_len / self.original_max_seq_len
            elif self.scaling_strategy == "linear":
                scale = self.scaling_factor
            else:
                base *= self.scaling_factor ** (self.dim / (self.dim - 2))
        idx = torch.arange(0, self.dim, 2, device=self.device, dtype=torch.float32)
        if base > torch.finfo(torch.float32).max:
            return torch.exp((-math.log(base) / self.dim) * idx) / scale
        return (1.0 / (base ** (idx / self.dim))) / scale

    def _table(self, length):
        # One immutable entry per instance. No allocation at maximum capacity.
        entry = self._last
        if entry is not None and entry[0] == length:
            return entry[1:]
        with torch.inference_mode(False):
            pos = torch.arange(length, device=self.device, dtype=torch.float32)
            phase = torch.outer(pos, self._compute_inv_freq(length))
            entry = length, phase.cos(), phase.sin()
        self._last = entry
        return entry[1:]

    @staticmethod
    def _rotate_half(x):
        left, right = x.chunk(2, dim=-1)
        return torch.cat((-right, left), dim=-1)

    def apply_rotary_pos_emb(self, x, seq_len=None):
        if x.ndim != 4 or x.shape[-1] != self.dim or not x.is_floating_point():
            raise ValueError("expected a floating tensor [batch, heads, time, dim]")
        n = x.size(2) if seq_len is None else seq_len
        if type(n) is not int or n != x.size(2) or n > self.max_cached_seq_len:
            raise ValueError("length must match the time axis and fit the capacity")
        cos, sin = self._table(n)
        if cos.device != x.device:
            raise ValueError("configure the layer on the input device")
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        y = x.to(dtype)
        out = y * cos.repeat(1, 2) + self._rotate_half(y) * sin.repeat(1, 2)
        return out.to(x.dtype)
