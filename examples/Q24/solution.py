"""
Encoder-Decoder Transformer Block Implementation

This module implements a complete Transformer encoder-decoder architecture with:
- Multi-head self-attention
- Multi-head cross-attention
- Position-wise feed-forward networks
- Layer normalization and residual connections
- Proper masking for variable-length sequences
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


def _scores_fp32(query, key):
    """Upcast half-precision inputs before multiplication to avoid score overflow."""
    if query.dtype in (torch.float16, torch.bfloat16):
        with torch.autocast(device_type=query.device.type, enabled=False):
            return query.float() @ key.float().transpose(-2, -1)
    return query @ key.transpose(-2, -1)


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism with optional masking.

    Implements scaled dot-product attention across multiple heads:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        if any(type(v) is not int or v <= 0 for v in (num_heads, d_model)) or d_model % num_heads:
            raise ValueError("positive head count must divide positive model width")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Q, K, V and output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, d_k).

        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, d_k)
        """
        batch_size, seq_len, d_model = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combine heads back to original dimension.

        Args:
            x: Tensor of shape (batch_size, num_heads, seq_len, d_k)

        Returns:
            Tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, num_heads, seq_len, d_k = x.size()
        x = x.transpose(1, 2)
        return x.contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of multi-head attention.

        Args:
            query: Query tensor (batch_size, tgt_len, d_model)
            key: Key tensor (batch_size, src_len, d_model)
            value: Value tensor (batch_size, src_len, d_model)
            mask: True keeps a key. For ambiguous 2D masks add explicit axes.
                  - For self-attention: (batch_size, seq_len) or (seq_len, seq_len)
                  - For cross-attention: (batch_size, src_len)

        Returns:
            Output tensor (batch_size, tgt_len, d_model)
        """
        if any(x.ndim != 3 or x.size(-1) != self.d_model or not x.is_floating_point()
               for x in (query, key, value)):
            raise ValueError("expected rank-three floating inputs with model width")
        if not query.size(0) == key.size(0) == value.size(0):
            raise ValueError("query, key and value batch sizes must agree")
        if key.size(1) != value.size(1) or key.size(1) == 0:
            raise ValueError("nonempty keys and values must have the same length")
        batch_size = query.size(0)

        # Linear projections and split into heads
        Q = self.split_heads(self.W_q(query))  # (batch, num_heads, tgt_len, d_k)
        K = self.split_heads(self.W_k(key))     # (batch, num_heads, src_len, d_k)
        V = self.split_heads(self.W_v(value))   # (batch, num_heads, src_len, d_k)

        # Scaled dot-product attention
        scores = _scores_fp32(Q, K) / math.sqrt(self.d_k)
        # scores: (batch, num_heads, tgt_len, src_len)

        if mask is not None:
            if mask.dim() == 2:
                if batch_size == query.size(1) == mask.size(0):
                    raise ValueError("ambiguous rank-2 mask: use [B,1,1,S] or [1,1,T,S]")
                if mask.shape == (batch_size, key.size(1)):
                    mask = mask[:, None, None, :]
                elif mask.shape == (query.size(1), key.size(1)):
                    mask = mask[None, None, :, :]
                else:
                    raise ValueError("incorrect rank-2 visibility mask")
            elif mask.dim() == 3:
                mask = mask[:, None, :, :]
            elif mask.dim() != 4:
                raise ValueError("visibility mask must have rank 2, 3 or 4")
            visible = (mask != 0).expand_as(scores)
            if not visible.any(-1).all():
                raise ValueError("attention source has no visible key")
            scores = scores.masked_fill(~visible, -torch.inf)

        # Apply softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        context = torch.matmul(attn_weights.to(V.dtype), V)  # (batch, num_heads, tgt_len, d_k)

        # Combine heads and apply output projection
        context = self.combine_heads(context)  # (batch, tgt_len, d_model)
        output = self.W_o(context)

        return output


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise feed-forward network.

    FFN(x) = ReLU(xW1 + b1)W2 + b2
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of the model
            d_ff: Dimension of the feed-forward layer
            dropout: Dropout probability
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)

        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        x = self.linear1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class EncoderBlock(nn.Module):
    """
    Single Transformer encoder block.

    Architecture:
        x -> [Self-Attention + Residual + LayerNorm] ->
             [FFN + Residual + LayerNorm] -> output
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            d_ff: Dimension of feed-forward layer
            dropout: Dropout probability
        """
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of encoder block.

        Args:
            src: Source tensor (batch_size, src_len, d_model)
            src_mask: Optional padding mask (batch_size, src_len)
                     True/1 for valid positions, False/0 for padding

        Returns:
            Output tensor (batch_size, src_len, d_model)
        """
        # Self-attention with residual connection and layer norm
        # The block API knows that src_mask is a per-sample keep mask.
        if src_mask is not None and src_mask.dim() == 2:
            if src_mask.shape != src.shape[:2]:
                raise ValueError("src_mask must have shape [B,S]")
            src_mask = src_mask[:, None, None, :]
        attn_output = self.self_attn(src, src, src, src_mask)
        src = self.norm1(src + self.dropout1(attn_output))

        # Feed-forward with residual connection and layer norm
        ffn_output = self.ffn(src)
        src = self.norm2(src + self.dropout2(ffn_output))

        return src


class DecoderBlock(nn.Module):
    """
    Single Transformer decoder block.

    Architecture:
        x -> [Masked Self-Attention + Residual + LayerNorm] ->
             [Cross-Attention + Residual + LayerNorm] ->
             [FFN + Residual + LayerNorm] -> output
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            d_ff: Dimension of feed-forward layer
            dropout: Dropout probability
        """
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of decoder block.

        Args:
            tgt: Target tensor (batch_size, tgt_len, d_model)
            memory: Encoder output (batch_size, src_len, d_model)
            tgt_mask: Optional causal mask (tgt_len, tgt_len)
                     Lower triangular matrix: True/1 for visible, False/0 for masked
            memory_mask: Optional padding mask (batch_size, src_len)
                        True/1 for valid positions, False/0 for padding

        Returns:
            Output tensor (batch_size, tgt_len, d_model)
        """
        if tgt.ndim != 3 or memory.ndim != 3 or tgt.size(0) != memory.size(0):
            raise ValueError("target and memory must be rank-three tensors with equal batch sizes")
        if tgt.size(-1) != self.self_attn.d_model or memory.size(-1) != self.self_attn.d_model:
            raise ValueError("target and memory must match model width")
        # Masked self-attention with residual connection and layer norm
        # Disambiguate by argument, even when the batch and time dimensions tie.
        if tgt_mask is not None and tgt_mask.dim() == 2:
            if tgt_mask.shape != (tgt.size(1), tgt.size(1)):
                raise ValueError("tgt_mask must have shape [T,T]")
            tgt_mask = tgt_mask[None, None, :, :]
        if memory_mask is not None and memory_mask.dim() == 2:
            if memory_mask.shape != memory.shape[:2]:
                raise ValueError("memory_mask must have shape [B,S]")
            memory_mask = memory_mask[:, None, None, :]
        self_attn_output = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = self.norm1(tgt + self.dropout1(self_attn_output))

        # Cross-attention with encoder output
        cross_attn_output = self.cross_attn(tgt, memory, memory, memory_mask)
        tgt = self.norm2(tgt + self.dropout2(cross_attn_output))

        # Feed-forward with residual connection and layer norm
        ffn_output = self.ffn(tgt)
        tgt = self.norm3(tgt + self.dropout3(ffn_output))

        return tgt


def generate_causal_mask(size: int, device: torch.device = None) -> torch.Tensor:
    """
    Generate causal (look-ahead) mask for decoder self-attention.

    Args:
        size: Sequence length
        device: Device to create tensor on

    Returns:
        Lower triangular mask of shape (size, size)
        True/1 for positions that can be attended to, False/0 for masked
    """
    mask = torch.tril(torch.ones(size, size, device=device)).bool()
    return mask


def generate_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Generate padding mask from sequence tensor.

    Args:
        seq: Sequence tensor (batch_size, seq_len)
        pad_idx: Index representing padding token

    Returns:
        Mask of shape (batch_size, seq_len)
        True/1 for valid positions, False/0 for padding
    """
    return (seq != pad_idx)


# Example usage and testing
if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)

    # Model parameters
    batch_size = 2
    src_len = 10
    tgt_len = 8
    d_model = 512
    num_heads = 8
    d_ff = 2048
    dropout = 0.1

    print("=== Encoder-Decoder Transformer Block Test ===\n")

    # Create encoder and decoder blocks
    encoder = EncoderBlock(d_model, num_heads, d_ff, dropout)
    decoder = DecoderBlock(d_model, num_heads, d_ff, dropout)

    # Set to evaluation mode to disable dropout
    encoder.eval()
    decoder.eval()

    # Sample inputs
    src = torch.randn(batch_size, src_len, d_model)
    tgt = torch.randn(batch_size, tgt_len, d_model)

    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}\n")

    # Test 1: No masking
    print("Test 1: No masking")
    with torch.no_grad():
        encoder_output = encoder(src)
        decoder_output = decoder(tgt, encoder_output)
    print(f"Encoder output shape: {encoder_output.shape}")
    print(f"Decoder output shape: {decoder_output.shape}\n")

    # Test 2: With causal mask
    print("Test 2: With causal mask")
    tgt_mask = generate_causal_mask(tgt_len)
    print(f"Causal mask shape: {tgt_mask.shape}")
    print(f"Causal mask:\n{tgt_mask.int()}\n")

    with torch.no_grad():
        encoder_output = encoder(src)
        decoder_output = decoder(tgt, encoder_output, tgt_mask)
    print(f"Decoder output shape: {decoder_output.shape}\n")

    # Test 3: With padding mask
    print("Test 3: With padding masks")
    src_mask = torch.ones(batch_size, src_len).bool()
    src_mask[0, 7:] = False  # Mask last 3 positions of first sample
    src_mask[1, 9:] = False  # Mask last position of second sample

    print(f"Source padding mask:\n{src_mask.int()}\n")

    with torch.no_grad():
        encoder_output = encoder(src, src_mask)
        decoder_output = decoder(tgt, encoder_output, tgt_mask, src_mask)
    print(f"Decoder output shape: {decoder_output.shape}\n")

    # Test 4: Different sequence lengths
    print("Test 4: Variable sequence lengths")
    src_short = torch.randn(batch_size, 5, d_model)
    tgt_long = torch.randn(batch_size, 12, d_model)
    tgt_mask_long = generate_causal_mask(12)

    with torch.no_grad():
        encoder_output = encoder(src_short)
        decoder_output = decoder(tgt_long, encoder_output, tgt_mask_long)
    print(f"Short source shape: {src_short.shape}")
    print(f"Long target shape: {tgt_long.shape}")
    print(f"Decoder output shape: {decoder_output.shape}\n")

    print("All tests passed!")
