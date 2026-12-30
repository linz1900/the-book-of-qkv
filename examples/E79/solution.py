"""
KV Cache Quantization Implementation (INT8/INT4)

Educational quantized KV cache with symmetric quantization and multiple granularities.
"""

import math
import torch
import torch.nn.functional as F
from typing import Tuple, Literal, Optional


class QuantizedKVCache:
    """
    Quantized KV cache with INT8/INT4 compression.

    Supports multiple quantization granularities:
    - per_tensor: Single scale for entire tensor
    - per_token: Scale per sequence position
    - per_channel: Scale per head dimension
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float16,
        *, clip_abs: Optional[float] = None
    ):
        """
        Initialize quantized KV cache.

        Args:
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            head_dim: Dimension per head
            max_seq_len: Maximum sequence length
            dtype: Data type for dequantized tensors (float16 or float32)
        """
        if any(type(n) is not int or n <= 0 for n in (num_layers,num_heads,head_dim,max_seq_len)) or dtype not in (torch.float16, torch.float32):
            raise ValueError("positive cache dimensions and FP16/FP32 storage required")
        if clip_abs is not None and (type(clip_abs) not in (float, int) or not math.isfinite(clip_abs)
                                     or not 0 < clip_abs <= torch.finfo(torch.float32).max):
            raise ValueError("clip_abs must be positive and finite in working precision")
        self.clip_abs = clip_abs
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype

        # Storage for quantized data and scales
        # keys_quant[layer] = (quantized_data, scales, method, granularity, seq_len)
        self.keys_quant = {}
        self.values_quant = {}

        # Track current sequence length per layer
        self.seq_lengths = [0] * num_layers

    def quantize_int8(
        self,
        tensor: torch.Tensor,
        granularity: Literal['per_tensor', 'per_token', 'per_channel']
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to INT8 with symmetric quantization.

        Args:
            tensor: Input tensor (B, H, S, D)
            granularity: Quantization granularity

        Returns:
            quantized: INT8 tensor (B, H, S, D)
            scales: Scale factors for dequantization
        """
        B, H, S, D = tensor.shape
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError("expected finite floating point values")
        work = tensor.double() if tensor.dtype == torch.float64 else tensor.float()
        if self.clip_abs is not None:
            work = work.clamp(-self.clip_abs, self.clip_abs)
        if granularity == 'per_tensor':
            abs_max = work.abs().max().reshape(1,1,1,1)
        elif granularity == 'per_token':
            abs_max = work.abs().amax(dim=3,keepdim=True)
        elif granularity == 'per_channel':
            abs_max = work.abs().amax(dim=2,keepdim=True)
        else:
            raise ValueError(f"Unknown granularity: {granularity}")
        # Use the same scale for rounding and reconstruction. Represent zero exactly.
        scales = torch.where(abs_max == 0, torch.ones_like(abs_max), abs_max / 127)
        stored = scales.to(self.dtype)
        if not torch.isfinite(stored).all() or (stored == 0).any():
            raise ValueError("scale cannot be represented in selected dtype")
        scales = stored.to(work.dtype)
        tensor = work
        quantized = torch.clamp(
            torch.round(tensor / scales),
            -127,
            127
        ).to(torch.int8)

        return quantized, scales.to(self.dtype)

    def dequantize_int8(
        self,
        quantized: torch.Tensor,
        scales: torch.Tensor
    ) -> torch.Tensor:
        """
        Dequantize INT8 tensor.

        Args:
            quantized: INT8 tensor (B, H, S, D)
            scales: Scale factors

        Returns:
            dequantized: FP16/FP32 tensor
        """
        return self._restore(quantized, scales)

    def _restore(self, codes, scales):
        # Rounding a scale up can push a valid FP16 endpoint past 65504.
        # Saturate the decoded grid so a blocked value cannot cause 0 * inf.
        limit = torch.finfo(self.dtype).max
        return (codes.to(self.dtype) * scales).clamp(-limit, limit)

    def quantize_int4(
        self,
        tensor: torch.Tensor,
        granularity: Literal['per_tensor', 'per_token', 'per_channel']
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to INT4 (packed as 2 values per byte).

        Args:
            tensor: Input tensor (B, H, S, D)
            granularity: Quantization granularity

        Returns:
            packed: Packed INT4 tensor as uint8 (B, H, S, ceil(D/2))
            scales: Scale factors for dequantization
        """
        B, H, S, D = tensor.shape
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError("expected finite floating point values")
        work = tensor.double() if tensor.dtype == torch.float64 else tensor.float()
        if self.clip_abs is not None:
            work = work.clamp(-self.clip_abs, self.clip_abs)
        if granularity == 'per_tensor':
            abs_max = work.abs().max().reshape(1,1,1,1)
        elif granularity == 'per_token':
            abs_max = work.abs().amax(dim=3,keepdim=True)
        elif granularity == 'per_channel':
            abs_max = work.abs().amax(dim=2,keepdim=True)
        else:
            raise ValueError(f"Unknown granularity: {granularity}")
        # Use the same scale for rounding and reconstruction. Represent zero exactly.
        scales = torch.where(abs_max == 0, torch.ones_like(abs_max), abs_max / 7)
        stored = scales.to(self.dtype)
        if not torch.isfinite(stored).all() or (stored == 0).any():
            raise ValueError("scale cannot be represented in selected dtype")
        scales = stored.to(work.dtype)
        tensor = work
        quantized = torch.clamp(
            torch.round(tensor / scales),
            -7,
            7
        ).to(torch.int8)

        # Pack 2 INT4 values into 1 byte
        # Handle odd dimensions by padding
        if D % 2 == 1:
            # Pad last dimension
            quantized = F.pad(quantized, (0, 1), value=0)
            D_padded = D + 1
        else:
            D_padded = D

        # Reshape to (B, H, S, ceil(D/2), 2)
        quantized = quantized.view(B, H, S, D_padded // 2, 2)

        # Pack: low 4 bits = first value + 8, high 4 bits = second value + 8
        # We offset by 8 to store -7..7 as 1..15 (avoiding sign issues)
        packed = ((quantized[..., 0] + 8) & 0xF) | (((quantized[..., 1] + 8) & 0xF) << 4)
        packed = packed.to(torch.uint8)

        return packed, scales.to(self.dtype)

    def dequantize_int4(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        original_dim: int
    ) -> torch.Tensor:
        """
        Dequantize packed INT4 tensor.

        Args:
            packed: Packed uint8 tensor (B, H, S, ceil(D/2))
            scales: Scale factors
            original_dim: Original last dimension (before packing)

        Returns:
            dequantized: FP16/FP32 tensor (B, H, S, D)
        """
        B, H, S, D_packed = packed.shape

        # Unpack: Extract low and high 4 bits
        low = (packed & 0xF).to(torch.int8) - 8
        high = ((packed >> 4) & 0xF).to(torch.int8) - 8

        # Interleave back
        unpacked = torch.stack([low, high], dim=-1)  # (B, H, S, ceil(D/2), 2)
        unpacked = unpacked.view(B, H, S, -1)  # (B, H, S, D or D+1)

        # Remove padding if needed
        if original_dim % 2 == 1:
            unpacked = unpacked[..., :original_dim]

        return self._restore(unpacked, scales)

    def append(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        method: Literal['int8', 'int4'] = 'int8',
        granularity: Literal['per_tensor', 'per_token', 'per_channel'] = 'per_token'
    ) -> None:
        """
        Append new keys/values to cache with quantization.

        Args:
            layer_idx: Layer index
            keys: New keys (B, H, S_new, D)
            values: New values (B, H, S_new, D)
            method: Quantization method ('int8' or 'int4')
            granularity: Quantization granularity
        """
        B, H, S_new, D = keys.shape
        if type(layer_idx) is not int or not 0 <= layer_idx < self.num_layers or keys.shape!=values.shape or (H,D)!=(self.num_heads,self.head_dim):
            raise ValueError("invalid layer or K/V shape")
        if keys.device != values.device or not B:
            raise ValueError("incompatible K/V storage")
        if layer_idx in self.keys_quant:
            prev = self.keys_quant[layer_idx]['data']
            if (B, keys.device) != (prev.size(0), prev.device):
                raise ValueError("cannot change batch size or device within a layer")
        if self.seq_lengths[layer_idx]+S_new>self.max_seq_len:
            raise ValueError("cache capacity exceeded")
        if not S_new:
            return

        # Quantize new data
        if method == 'int8':
            k_quant, k_scales = self.quantize_int8(keys, granularity)
            v_quant, v_scales = self.quantize_int8(values, granularity)
        elif method == 'int4':
            k_quant, k_scales = self.quantize_int4(keys, granularity)
            v_quant, v_scales = self.quantize_int4(values, granularity)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Append or initialize
        if type(layer_idx) is not int or layer_idx not in self.keys_quant:
            # Initialize
            self.keys_quant[layer_idx] = {
                'lengths': [S_new],
                'data': k_quant,
                'scales': k_scales,
                'method': method,
                'granularity': granularity,
                'original_dim': D
            }
            self.values_quant[layer_idx] = {
                'lengths': [S_new],
                'data': v_quant,
                'scales': v_scales,
                'method': method,
                'granularity': granularity,
                'original_dim': D
            }
            self.seq_lengths[layer_idx] = S_new
        else:
            # Concatenate along sequence dimension
            k_prev = self.keys_quant[layer_idx]
            v_prev = self.values_quant[layer_idx]

            # Check method compatibility
            if k_prev['method'] != method or k_prev['granularity'] != granularity:
                raise ValueError("Cannot append with different quantization method/granularity")

            # Concatenate quantized data
            # One scale per chunk or per token. Build both updates before committing.
            def extend(old, data, scale):
                return dict(old, lengths=old['lengths']+[S_new],
                            data=torch.cat((old['data'],data),dim=2),
                            scales=torch.cat((old['scales'],scale),dim=2))
            self.keys_quant[layer_idx],self.values_quant[layer_idx] = (
                extend(k_prev,k_quant,k_scales),extend(v_prev,v_quant,v_scales))
            self.seq_lengths[layer_idx] += S_new

    def get_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve dequantized keys and values.

        Args:
            layer_idx: Layer index

        Returns:
            keys: Dequantized keys (B, H, S, D)
            values: Dequantized values (B, H, S, D)
        """
        if type(layer_idx) is not int or layer_idx not in self.keys_quant:
            raise ValueError(f"Layer {layer_idx} not found in cache")

        k_info = self.keys_quant[layer_idx]
        v_info = self.values_quant[layer_idx]

        # Dequantize
        def decode(info):
            scales=info['scales']
            if info['granularity']!='per_token' and len(info['lengths'])>1:
                repeats=torch.tensor(info['lengths'],device=scales.device)
                scales=torch.repeat_interleave(scales,repeats,dim=2)
            if info['method']=='int8':
                return self.dequantize_int8(info['data'],scales)
            return self.dequantize_int4(info['data'],scales,info['original_dim'])
        keys,values=decode(k_info),decode(v_info)
        return keys, values

    def compute_attention(
        self,
        layer_idx: int,
        query: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute attention with on-the-fly dequantization.

        Args:
            layer_idx: Layer index
            query: Query tensor (B, H, S_q, D)
            mask: Boolean visibility (True allows attention) or additive bias (-inf blocks),
                broadcastable to (B, H, S_q, S_kv).

        Returns:
            output: Attention output (B, H, S_q, D)
        """
        # Get dequantized KV
        keys, values = self.get_kv(layer_idx)

        if (query.ndim != 4 or query.shape[:2] != keys.shape[:2] or query.size(-1) != self.head_dim
                or query.device != keys.device or not query.is_floating_point()):
            raise ValueError("expected floating Q matching batch, heads, width and device")
        # Widen the dot product before scaling, even under autocast.
        work = torch.float64 if torch.float64 in (query.dtype, keys.dtype) else torch.float32
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = (query.to(work) @ keys.to(work).transpose(-2, -1)) * (query.size(-1) ** -0.5)

        if mask is None and not torch.isfinite(scores).all():
            raise ValueError("nonfinite visible score")
        if mask is not None:
            if mask.device != scores.device:
                raise ValueError("put mask on query device")
            try:
                mask = mask.expand_as(scores)
            except RuntimeError as exc:
                raise ValueError("mask cannot broadcast to scores") from exc
            if mask.dtype == torch.bool:
                if (mask & ~torch.isfinite(scores)).any():
                    raise ValueError("nonfinite visible score")
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                if not mask.is_floating_point() or (mask.isnan() | mask.isposinf()).any():
                    raise ValueError("expected boolean visibility or finite biases and -inf")
                suppressed = torch.isneginf(mask)
                scores = scores.masked_fill(suppressed, 0.) + mask
                if (torch.isfinite(mask) & ~torch.isfinite(scores)).any():
                    raise ValueError("nonfinite visible score")

        # Softmax must see finite input on empty rows, also during backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        weights = scores.masked_fill(blocked, 0.).softmax(dim=-1).masked_fill(blocked, 0.)
        output = (weights @ values.to(weights.dtype)).to(query.dtype)

        return output

    def memory_saved_ratio(self) -> float:
        """
        Calculate memory savings compared to FP16 storage.

        Returns:
            ratio: Memory saved as fraction (0.5 means 50% saved)
        """
        total_original_bytes = 0
        total_compressed_bytes = 0

        for layer_idx in self.keys_quant:
            k_info = self.keys_quant[layer_idx]
            v_info = self.values_quant[layer_idx]

            # Original size (FP16 = 2 bytes)
            B, H, S = k_info['data'].shape[:3]
            D = k_info['original_dim']

            original_bytes_per_tensor = B * H * S * D * 2
            total_original_bytes += 2 * original_bytes_per_tensor  # keys + values

            # Compressed size
            if k_info['method'] == 'int8':
                compressed_bytes_per_tensor = B * H * S * D * 1  # INT8 = 1 byte
            else:  # int4
                D_packed = (D + 1) // 2
                compressed_bytes_per_tensor = B * H * S * D_packed * 1  # Packed INT4

            # Add scale storage (negligible but include for accuracy)
            scale_bytes = k_info['scales'].numel() * k_info['scales'].element_size()
            compressed_bytes_per_tensor += scale_bytes

            total_compressed_bytes += 2 * compressed_bytes_per_tensor

        if total_original_bytes == 0:
            return 0.0

        return 1.0 - (total_compressed_bytes / total_original_bytes)


def create_quantized_kv_cache(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    max_seq_len: int,
    dtype: torch.dtype = torch.float16,
    *, clip_abs: Optional[float] = None
) -> QuantizedKVCache:
    """
    Factory function to create quantized KV cache.

    Args:
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        head_dim: Dimension per head
        max_seq_len: Maximum sequence length
        dtype: Data type for dequantized tensors

    Returns:
        cache: Initialized QuantizedKVCache
    """
    return QuantizedKVCache(num_layers, num_heads, head_dim, max_seq_len, dtype, clip_abs=clip_abs)
