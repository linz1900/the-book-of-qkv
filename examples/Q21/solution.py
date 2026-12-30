"""
Solution: Attention Dropout vs Residual Dropout

Key Points:
1. Attention dropout: Applied to attention weights (post-softmax)
2. Residual dropout: Applied to output (pre-residual connection)
3. Both respect train/eval mode via nn.Dropout modules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class AttentionWithDropout(nn.Module):
    """
    Multi-head self-attention with separate attention and residual dropout.

    Architecture:
        Input -> Q,K,V projections -> Multi-head Attention -> Attention Dropout
        -> Concatenate -> Output Projection -> Residual Dropout -> + Residual
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        attention_dropout: float = 0.1,
        residual_dropout: float = 0.1
    ):
        """
        Args:
            d_model: Model dimension (must be divisible by n_heads)
            n_heads: Number of attention heads
            attention_dropout: Dropout rate for attention weights
            residual_dropout: Dropout rate for residual connection
        """
        super().__init__()

        if any(type(v) is not int or v <= 0 for v in (d_model, n_heads)):
            raise ValueError("positive integer dimensions required")
        if any(not 0 <= p <= 1 for p in (attention_dropout, residual_dropout)):
            raise ValueError("probabilities must lie in [0, 1]")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # Dimension per head
        self.scale = 1.0 / math.sqrt(self.d_k)

        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

        # Two separate dropout modules
        # nn.Dropout automatically respects train()/eval() modes
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.residual_dropout = nn.Dropout(residual_dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with attention and residual dropout.

        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Attention mask (batch_size, seq_len, seq_len) or
                  (batch_size, 1, seq_len, seq_len)
                  True/1 means position should be masked out

        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape

        # Save input for residual connection
        residual = x

        # 1. Linear projections: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 2. Reshape for multi-head attention
        # (batch, seq_len, d_model) -> (batch, seq_len, n_heads, d_k)
        # -> (batch, n_heads, seq_len, d_k)
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 3. Compute attention scores
        # (batch, n_heads, seq_len, d_k) @ (batch, n_heads, d_k, seq_len)
        # -> (batch, n_heads, seq_len, seq_len)
        work = torch.float64 if Q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=Q.device.type, enabled=False):
            scores = (Q.to(work) @ K.to(work).transpose(-2, -1)) * self.scale

        # 4. Apply mask if provided
        if mask is not None:
            # Ensure mask has correct shape
            if mask.dim() == 3:
                # (batch, seq_len, seq_len) -> (batch, 1, seq_len, seq_len)
                mask = mask.unsqueeze(1)

            # Set masked positions to -inf before softmax
            # This ensures they get 0 weight after softmax
            scores = scores.masked_fill(mask.bool(), float('-inf'))

        # 5. Apply softmax to get attention weights
        # (batch, n_heads, seq_len, seq_len)
        # Do not evaluate softmax(-inf, ..., -inf), even in backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        attention_weights = F.softmax(scores.masked_fill(blocked, 0), dim=-1).masked_fill(blocked, 0)


        # 6. Apply ATTENTION DROPOUT to attention weights
        # This is the first dropout - applied to the attention distribution
        attention_weights_dropped = self.attention_dropout(attention_weights)

        # 7. Apply attention to values
        # (batch, n_heads, seq_len, seq_len) @ (batch, n_heads, seq_len, d_k)
        # -> (batch, n_heads, seq_len, d_k)
        context = torch.matmul(attention_weights_dropped.to(V.dtype), V)

        # 8. Concatenate heads
        # (batch, n_heads, seq_len, d_k) -> (batch, seq_len, n_heads, d_k)
        # -> (batch, seq_len, d_model)
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, self.d_model)

        # 9. Output projection
        output = self.out_proj(context)

        # 10. Apply RESIDUAL DROPOUT to output
        # This is the second dropout - applied before residual connection
        output = self.residual_dropout(output)

        # 11. Add residual connection
        output = output + residual

        return output

    def get_attention_weights(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get attention weights without dropout for visualization.

        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Attention mask

        Returns:
            Attention weights (batch_size, n_heads, seq_len, seq_len)
        """
        batch_size, seq_len, d_model = x.shape

        # Linear projections
        Q = self.q_proj(x)
        K = self.k_proj(x)

        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Compute attention scores
        work = torch.float64 if Q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=Q.device.type, enabled=False):
            scores = (Q.to(work) @ K.to(work).transpose(-2, -1)) * self.scale

        # Apply mask if provided
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask.bool(), float('-inf'))

        # Apply softmax
        # Do not evaluate softmax(-inf, ..., -inf), even in backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        attention_weights = F.softmax(scores.masked_fill(blocked, 0), dim=-1).masked_fill(blocked, 0)

        return attention_weights.to(Q.dtype)


# Example usage and verification
if __name__ == "__main__":
    # Set seed for reproducibility
    torch.manual_seed(42)

    # Initialize model
    d_model = 512
    n_heads = 8
    attention_dropout = 0.1
    residual_dropout = 0.1

    model = AttentionWithDropout(d_model, n_heads, attention_dropout, residual_dropout)

    # Create sample input
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, d_model)

    # Create causal mask (for autoregressive models)
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

    print("=== Training Mode ===")
    model.train()

    # Forward pass 1
    output1 = model(x, causal_mask)
    print(f"Output 1 shape: {output1.shape}")
    print(f"Output 1 mean: {output1.mean().item():.6f}")

    # Forward pass 2 (should be different due to dropout randomness)
    output2 = model(x, causal_mask)
    print(f"Output 2 mean: {output2.mean().item():.6f}")
    print(f"Outputs are different (dropout active): {not torch.allclose(output1, output2, atol=1e-3)}")

    print("\n=== Evaluation Mode ===")
    model.eval()

    # Forward pass 1
    output_eval1 = model(x, causal_mask)
    print(f"Eval Output 1 mean: {output_eval1.mean().item():.6f}")

    # Forward pass 2 (should be identical - no dropout)
    output_eval2 = model(x, causal_mask)
    print(f"Eval Output 2 mean: {output_eval2.mean().item():.6f}")
    print(f"Outputs are identical (dropout disabled): {torch.allclose(output_eval1, output_eval2, atol=1e-6)}")

    print("\n=== Attention Weights ===")
    attention_weights = model.get_attention_weights(x, causal_mask)
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"Attention weights sum (should be 1.0): {attention_weights[0, 0, 0].sum().item():.6f}")

    # Verify causal masking
    print(f"Upper triangular is zero (causal mask): {torch.allclose(attention_weights[0, 0].triu(1), torch.zeros_like(attention_weights[0, 0].triu(1)))}")
