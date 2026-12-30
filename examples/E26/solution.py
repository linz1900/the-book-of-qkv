"""
Decoder-Only Transformer Block Implementation

This module implements a teaching decoder block with Pre-LN architecture
and gated activation functions (SwiGLU/GEGLU).

Architecture follows modern LLM design principles:
- Pre-Layer Normalization for training stability
- Causal self-attention for autoregressive generation
- Gated activations for improved expressiveness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention mechanism.

    Implements scaled dot-product attention with causal masking to prevent
    attending to future positions in the sequence.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if min(d_model, n_heads) <= 0 or d_model % n_heads:
            raise ValueError("d_model must be positive and divisible by a positive n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Single matrix for Q, K, V projections (more efficient)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Optional causal mask (seq_len, seq_len) or (batch_size, seq_len, seq_len)
                  Values should be 1 for valid positions, 0 for masked positions

        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        B, L, D = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, L, 3*D)
        qkv = qkv.reshape(B, L, 3, self.n_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, L, d_k)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        work = torch.float64 if q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=q.device.type, enabled=False):
            attn_scores = (q.to(work) @ k.to(work).transpose(-2, -1)) * self.scale  # (B, n_heads, L, L)

        # An external permission can only restrict the causal triangle.
        allowed = torch.ones((L, L), device=x.device, dtype=torch.bool).tril()
        if mask is not None:
            if mask.shape not in ((L, L), (B, L, L)) or mask.device != x.device:
                raise ValueError("expected a shared [L,L] or batched [B,L,L] mask")
            if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
                raise ValueError("use binary permissions, not additive biases")
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            allowed = allowed & mask.bool()
        attn_scores = attn_scores.masked_fill(~allowed, -torch.inf)

        # Softmax and dropout
        # Do not evaluate softmax(-inf, ..., -inf), even in backward.
        blocked = torch.isneginf(attn_scores).all(dim=-1, keepdim=True)
        attn_weights = F.softmax(attn_scores.masked_fill(blocked, 0), dim=-1).masked_fill(blocked, 0)  # (B, n_heads, L, L)
        attn_weights = self.attn_dropout(attn_weights)

        # Apply attention to values
        out = torch.matmul(attn_weights.to(v.dtype), v)  # (B, n_heads, L, d_k)

        # Concatenate heads
        out = out.transpose(1, 2).contiguous().reshape(B, L, D)  # (B, L, D)

        # Final projection
        out = self.out_proj(out)
        out = self.resid_dropout(out)

        return out


class SwiGLU(nn.Module):
    """
    SwiGLU activation: SwiGLU(x) = Swish(xW) ⊗ xV

    Where Swish(x) = x * sigmoid(x), also known as SiLU in PyTorch.
    Used in models like PaLM, LLaMA.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor where last dimension is 2*d_ff (gate and value concatenated)

        Returns:
            Output tensor with last dimension d_ff
        """
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x


class GEGLU(nn.Module):
    """
    GEGLU activation: GEGLU(x) = GELU(xW) ⊗ xV

    Gated version of GELU activation.
    Used in models like T5, various GPT variants.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor where last dimension is 2*d_ff (gate and value concatenated)

        Returns:
            Output tensor with last dimension d_ff
        """
        x, gate = x.chunk(2, dim=-1)
        return F.gelu(gate) * x


class GatedMLP(nn.Module):
    """
    Gated Multi-Layer Perceptron with SwiGLU or GEGLU activation.

    Architecture:
        x -> Linear(d_model, 2*d_ff) -> Gated_Activation -> Linear(d_ff, d_model)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = 'swiglu'):
        super().__init__()

        self.fc1 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        if activation == 'swiglu':
            self.activation = SwiGLU()
        elif activation == 'geglu':
            self.activation = GEGLU()
        else:
            raise ValueError(f"Unknown activation: {activation}. Choose 'swiglu' or 'geglu'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)

        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class DecoderBlock(nn.Module):
    """
    A single Decoder-only Transformer block with Pre-LN architecture.

    Architecture:
        x -> LN -> CausalSelfAttention -> Residual ->
        LN -> GatedMLP -> Residual -> output

    This is the core building block used in GPT-style models.

    Args:
        d_model (int): Model dimension (embedding size)
        n_heads (int): Number of attention heads
        d_ff (int): Feed-forward hidden dimension
        dropout (float): Dropout probability
        activation (str): Gated activation type, either 'swiglu' or 'geglu'
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = 'swiglu'
    ):
        super().__init__()

        if any(type(x) is not int or x <= 0 for x in (d_model, n_heads, d_ff)) or d_model % n_heads:
            raise ValueError("positive integer dimensions and exact head division required")
        if not 0 <= dropout <= 1:
            raise ValueError("dropout must be in [0, 1]")
        # Pre-LayerNorm for both sublayers
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        # Causal self-attention
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)

        # Gated MLP
        self.mlp = GatedMLP(d_model, d_ff, dropout, activation)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through the decoder block.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional causal mask of shape (seq_len, seq_len) or (batch_size, seq_len, seq_len)
                  If None, a causal mask will be created automatically

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        if x.ndim != 3 or x.size(-1) != self.attn.d_model or not x.is_floating_point():
            raise ValueError("expected floating input [B,L,D]")
        # Pre-LN + Attention + Residual
        x = x + self.attn(self.ln1(x), mask)

        # Pre-LN + MLP + Residual
        x = x + self.mlp(self.ln2(x))

        return x


# Example usage and testing
if __name__ == "__main__":
    # Test configuration
    batch_size = 4
    seq_len = 128
    d_model = 512
    n_heads = 8
    d_ff = 2048

    # Create decoder block with SwiGLU
    block_swiglu = DecoderBlock(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=0.1,
        activation='swiglu'
    )

    # Create decoder block with GEGLU
    block_geglu = DecoderBlock(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=0.1,
        activation='geglu'
    )

    # Test input
    x = torch.randn(batch_size, seq_len, d_model)

    # Test forward pass
    print("Testing SwiGLU block...")
    output_swiglu = block_swiglu(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_swiglu.shape}")
    assert output_swiglu.shape == x.shape, "Shape mismatch!"

    print("\nTesting GEGLU block...")
    output_geglu = block_geglu(x)
    print(f"Output shape: {output_geglu.shape}")
    assert output_geglu.shape == x.shape, "Shape mismatch!"

    # Test with explicit causal mask
    print("\nTesting with explicit causal mask...")
    mask = torch.tril(torch.ones(seq_len, seq_len))
    output_masked = block_swiglu(x, mask=mask)
    print(f"Output shape with mask: {output_masked.shape}")

    # Test causality
    print("\nVerifying causal property...")
    block_swiglu.eval()
    with torch.no_grad():
        # Generate output for full sequence
        full_output = block_swiglu(x)

        # Generate output for truncated sequence
        truncated_len = seq_len // 2
        truncated_output = block_swiglu(x[:, :truncated_len, :])

        # First half should be identical (causal property)
        diff = torch.abs(full_output[:, :truncated_len, :] - truncated_output).max()
        print(f"Max difference in first half: {diff.item()}")
        assert diff.item() < 1e-5

    print("\nAll tests passed!")
