"""
Production-grade Multi-Head Attention Implementation

This module implements Multi-Head Attention mechanism with full feature support:
- batch_first and seq_first layouts
- Arbitrary head dimensions
- Mask broadcasting
- Cross-attention support
- Numerical stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.

    Args:
        embed_dim: Total dimension of the model
        num_heads: Number of parallel attention heads
        dropout: Dropout probability on attention weights (default: 0.0)
        bias: Whether to add bias in linear layers (default: True)
        batch_first: If True, input/output tensors are (B, S, D), else (S, B, D)
        kdim: Total dimension of key (for cross-attention, default: embed_dim)
        vdim: Total dimension of value (for cross-attention, default: embed_dim)
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
        kdim: Optional[int] = None,
        vdim: Optional[int] = None,
        head_dim: Optional[int] = None,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout_p = dropout
        self.batch_first = batch_first

        # For cross-attention, kdim and vdim can differ from embed_dim
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim

        if any(type(x) is not int or x < 1 for x in (embed_dim,num_heads,self.kdim,self.vdim)):
            raise ValueError("positive dimensions required")
        if head_dim is None:
            if embed_dim % num_heads:
                raise ValueError("embed_dim must be divisible by num_heads when head_dim is omitted")
            head_dim = embed_dim // num_heads
        if type(head_dim) is not int or head_dim <= 0:
            raise ValueError("invalid head dimension")
        self.head_dim = head_dim
        self.inner = num_heads * head_dim
        self.q_proj = nn.Linear(embed_dim, self.inner, bias=bias)
        self.k_proj = nn.Linear(self.kdim, self.inner, bias=bias)
        self.v_proj = nn.Linear(self.vdim, self.inner, bias=bias)
        self.out_proj = nn.Linear(self.inner, embed_dim, bias=bias)

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of Multi-Head Attention.

        Args:
            query: Query tensor
                - If batch_first=True: (B, S_q, D_q)
                - If batch_first=False: (S_q, B, D_q)
            key: Key tensor
                - If batch_first=True: (B, S_k, D_k)
                - If batch_first=False: (S_k, B, D_k)
            value: Value tensor
                - If batch_first=True: (B, S_v, D_v)
                - If batch_first=False: (S_v, B, D_v)
            attn_mask: Attention mask (optional)
                - Can be 2D: (S_q, S_k)
                - Can be 3D: (B, S_q, S_k) or (B*num_heads, S_q, S_k)
                - Can be 4D: (B, num_heads, S_q, S_k)
                - Boolean True values indicate positions to MASK OUT
            key_padding_mask: Key padding mask (optional)
                - Shape: (B, S_k)
                - Boolean True values indicate positions to MASK OUT

        Returns:
            attn_output: Attention output with same shape as query
            attn_weights: Averaged attention weights (B, S_q, S_k)
        """
        for data, width in ((query, self.embed_dim), (key, self.kdim), (value, self.vdim)):
            if data.ndim != 3 or min(data.shape) < 1 or data.shape[-1] != width or not data.is_floating_point():
                raise ValueError("invalid input shape, width or dtype")
            if data.device != query.device or data.dtype != query.dtype:
                raise ValueError("match input devices and dtypes")
        batch_axis = 0 if self.batch_first else 1
        if not query.shape[batch_axis] == key.shape[batch_axis] == value.shape[batch_axis]:
            raise ValueError("query, key and value batch sizes must agree")
        self_attn = query is key and key is value
        # Handle batch_first layout
        if self.batch_first:
            # Input is (B, S, D), we keep it as is
            batch_size, seq_len_q, _ = query.shape
            _, seq_len_k, _ = key.shape
            _, seq_len_v, _ = value.shape
        else:
            # Input is (S, B, D), transpose to (B, S, D)
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
            batch_size, seq_len_q, _ = query.shape
            _, seq_len_k, _ = key.shape
            _, seq_len_v, _ = value.shape

        # Sanity check: key and value must have the same sequence length
        if seq_len_k != seq_len_v:
            raise ValueError(f"Key and value must have the same sequence length, got {seq_len_k} and {seq_len_v}")

        # Match the packed projection used by MultiheadAttention when Q=K=V.
        # Concatenation keeps the three learnable weight tensors independent.
        if self_attn and self.kdim == self.vdim == self.embed_dim:
            layers = (self.q_proj, self.k_proj, self.v_proj)
            weight = torch.cat([layer.weight for layer in layers])
            bias = None if self.q_proj.bias is None else torch.cat([layer.bias for layer in layers])
            # Use the sequence-major order of the packed reference projection.
            # A different accumulation order can affect nearly tied FP32 scores.
            packed = F.linear(query.transpose(0, 1), weight, bias)
            Q, K, V = (t.contiguous().transpose(0, 1) for t in packed.chunk(3, dim=-1))
        else:
            Q = self.q_proj(query)
            K = self.k_proj(key)
            V = self.v_proj(value)

        # Reshape and transpose for multi-head attention
        # From (B, S, inner) to (B, num_heads, S, head_dim)
        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len_v, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        # Q: (B, num_heads, S_q, head_dim)
        # K: (B, num_heads, S_k, head_dim)
        # scores: (B, num_heads, S_q, S_k)
        work = torch.float64 if Q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=Q.device.type, enabled=False):
            scores = (Q.to(work) * math.sqrt(1.0/self.head_dim)) @ K.to(work).transpose(-2, -1)

        for mask in (attn_mask, key_padding_mask):
            if mask is None:
                continue
            if mask.device != scores.device or mask.dtype not in (Q.dtype, torch.bool):
                raise ValueError("use Boolean or score dtype masks on the same device")
        if key_padding_mask is not None and key_padding_mask.shape != (batch_size, seq_len_k):
            raise ValueError("invalid key padding shape")
        # Apply attention mask
        if attn_mask is not None:
            if attn_mask.ndim in (2, 3) and attn_mask.shape[-2:] != (seq_len_q, seq_len_k):
                raise ValueError("expected query and key axes [N, M]")
            if attn_mask.ndim == 3 and attn_mask.size(0) not in (batch_size, batch_size * self.num_heads):
                raise ValueError("expected batch or flattened batch and head axis")
            if attn_mask.ndim == 4 and any(size not in (1, expected) for size, expected
                                            in zip(attn_mask.shape, scores.shape)):
                raise ValueError("attention mask cannot broadcast to score shape")
            # Convert boolean mask to float mask
            if attn_mask.dtype == torch.bool:
                # Create a float mask where True -> -inf, False -> 0
                attn_mask_float = torch.zeros_like(attn_mask, dtype=scores.dtype)
                attn_mask_float.masked_fill_(attn_mask, float('-inf'))
                attn_mask = attn_mask_float

            # Handle different mask dimensions
            if attn_mask.dim() == 2:
                # (S_q, S_k) -> (1, 1, S_q, S_k) for broadcasting
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                # Could be (B, S_q, S_k) or (B*num_heads, S_q, S_k)
                if attn_mask.size(0) == batch_size:
                    # (B, S_q, S_k) -> (B, 1, S_q, S_k)
                    attn_mask = attn_mask.unsqueeze(1)
                else:
                    # (B*num_heads, S_q, S_k) -> (B, num_heads, S_q, S_k)
                    attn_mask = attn_mask.reshape(batch_size, self.num_heads, seq_len_q, seq_len_k)
            elif attn_mask.dim() == 4:
                # Already (B, num_heads, S_q, S_k)
                pass
            else:
                raise ValueError(f"attn_mask should be 2D, 3D, or 4D, got {attn_mask.dim()}D")

            scores = scores + attn_mask

        # Apply key padding mask
        if key_padding_mask is not None:
            # key_padding_mask: (B, S_k)
            # Expand to (B, 1, 1, S_k) for broadcasting across heads and queries
            if key_padding_mask.dtype == torch.bool:
                key_padding_mask_float = torch.zeros(
                    batch_size, 1, 1, seq_len_k,
                    dtype=scores.dtype,
                    device=scores.device
                )
                key_padding_mask_float.masked_fill_(
                    key_padding_mask.unsqueeze(1).unsqueeze(2),
                    float('-inf')
                )
                scores = scores + key_padding_mask_float
            else:
                # Assume float mask with -inf for masked positions
                scores = scores + key_padding_mask.unsqueeze(1).unsqueeze(2)

        # Apply softmax to get attention weights
        # (B, num_heads, S_q, S_k)
        # Do not evaluate softmax(-inf, ..., -inf), even in backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        attn_weights = F.softmax(scores.masked_fill(blocked, 0), dim=-1).masked_fill(blocked, 0)

        # Apply dropout
        attn_weights = self.dropout(attn_weights)

        # Compute attention output
        # attn_weights: (B, num_heads, S_q, S_k)
        # V: (B, num_heads, S_v, head_dim)
        # attn_output: (B, num_heads, S_q, head_dim)
        attn_output = torch.matmul(attn_weights.to(V.dtype), V)

        # Reassemble heads before projecting back to embed_dim
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.inner
        )

        # Apply output projection
        attn_output = self.out_proj(attn_output)

        # Average attention weights across heads for return value
        # (B, num_heads, S_q, S_k) -> (B, S_q, S_k)
        attn_weights_avg = attn_weights.mean(dim=1).to(Q.dtype)

        # Handle batch_first layout for output
        if not self.batch_first:
            # Transpose back to (S, B, D)
            attn_output = attn_output.transpose(0, 1)

        return attn_output, attn_weights_avg


def multi_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    embed_dim: int,
    num_heads: int,
    dropout: float = 0.0,
    bias: bool = True,
    batch_first: bool = False,
    kdim: Optional[int] = None,
    vdim: Optional[int] = None,
    attn_mask: Optional[torch.Tensor] = None,
    key_padding_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Functional interface for Multi-Head Attention.

    This creates a temporary MultiHeadAttention module and runs forward pass.
    For production use, create a module instance instead to reuse weights.
    """
    mha = MultiHeadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=dropout,
        bias=bias,
        batch_first=batch_first,
        kdim=kdim,
        vdim=vdim,
    )
    if not query.is_floating_point():
        raise ValueError("expected floating-point inputs")
    mha.to(device=query.device, dtype=query.dtype)
    return mha(query, key, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
