import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
import math


def _scores_fp32(query, key):
    """Upcast half-precision inputs before multiplication to avoid score overflow."""
    if query.dtype in (torch.float16, torch.bfloat16):
        with torch.autocast(device_type=query.device.type, enabled=False):
            return query.float() @ key.float().transpose(-2, -1)
    return query @ key.transpose(-2, -1)


class AdvancedMultiHeadAttention(nn.Module):
    """
    Advanced Multi-Head Attention with custom configurations.

    Supports:
    - Custom head dimensions
    - Configurable bias terms
    - Optional output projection
    - Attention dropout
    - Flexible input shapes (batched/unbatched)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: Optional[int] = None,
        bias_qkv: bool = True,
        bias_out: bool = True,
        dropout: float = 0.0,
        output_projection: bool = True
    ):
        """
        Initialize Advanced Multi-Head Attention.

        Args:
            d_model: Input/output dimension
            num_heads: Number of attention heads
            head_dim: Dimension per head (default: d_model // num_heads)
            bias_qkv: Whether to use bias in Q, K, V projections
            bias_out: Whether to use bias in output projection
            dropout: Dropout probability for attention weights
            output_projection: Whether to apply output projection
        """
        super().__init__()

        # Validate inputs
        if type(d_model) is not int or type(num_heads) is not int or (
                head_dim is not None and type(head_dim) is not int):
            raise ValueError("integer model width, head count and head width required")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.d_model = d_model
        self.num_heads = num_heads

        # Set head dimension with default fallback
        if head_dim is None:
            if d_model % num_heads != 0:
                raise ValueError(
                    f"d_model ({d_model}) must be divisible by num_heads ({num_heads}) "
                    f"when head_dim is not specified"
                )
            self.head_dim = d_model // num_heads
        else:
            if head_dim <= 0:
                raise ValueError(f"head_dim must be positive, got {head_dim}")
            self.head_dim = head_dim

        self.bias_qkv = bias_qkv
        self.bias_out = bias_out
        self.dropout_p = dropout
        self.output_projection = output_projection

        # Total dimension after splitting into heads
        self.inner_dim = self.num_heads * self.head_dim

        # Q, K, V projection layers
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=bias_qkv)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=bias_qkv)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=bias_qkv)

        # Optional output projection
        if output_projection:
            self.out_proj = nn.Linear(self.inner_dim, d_model, bias=bias_out)
        else:
            self.out_proj = None
            # When no output projection, inner_dim should match d_model
            if self.inner_dim != d_model:
                raise ValueError(
                    f"When output_projection=False, num_heads * head_dim "
                    f"({self.inner_dim}) must equal d_model ({d_model})"
                )

        # Dropout layer
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

        # Scaling factor for attention scores
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, head_dim).

        Args:
            x: Shape (batch, seq_len, inner_dim)

        Returns:
            Shape (batch, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.shape
        # Reshape: (batch, seq_len, num_heads, head_dim)
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        # Transpose: (batch, num_heads, seq_len, head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Merge heads back to single dimension.

        Args:
            x: Shape (batch, num_heads, seq_len, head_dim)

        Returns:
            Shape (batch, seq_len, inner_dim)
        """
        batch_size, num_heads, seq_len, head_dim = x.shape
        # Transpose: (batch, seq_len, num_heads, head_dim)
        x = x.transpose(1, 2)
        # Reshape: (batch, seq_len, inner_dim)
        return x.reshape(batch_size, seq_len, self.inner_dim)

    def _compute_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.

        Args:
            query: Shape (batch, num_heads, seq_len, head_dim)
            key: Shape (batch, num_heads, src_len, head_dim)
            value: Shape (batch, num_heads, src_len, head_dim)
            mask: Optional, shape (batch, 1, seq_len, src_len) or broadcastable

        Returns:
            output: Shape (batch, num_heads, seq_len, head_dim)
            attention_weights: Shape (batch, num_heads, seq_len, src_len)
        """
        # Compute attention scores: Q @ K^T / sqrt(head_dim)
        # (batch, num_heads, seq_len, head_dim) @ (batch, num_heads, head_dim, src_len)
        # -> (batch, num_heads, seq_len, src_len)
        attention_scores = _scores_fp32(query, key) * self.scale

        # Apply mask if provided
        if mask is not None:
            # Ensure mask has correct shape for broadcasting
            if mask.dim() == 2:
                # (seq_len, src_len) -> (1, 1, seq_len, src_len)
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                # (batch, seq_len, src_len) -> (batch, 1, seq_len, src_len)
                mask = mask.unsqueeze(1)

            elif mask.ndim != 4:
                raise ValueError("mask must have two, three or four axes")
            if mask.dtype != torch.bool and not mask.is_floating_point():
                raise ValueError("use a Boolean or floating mask")
            try:
                mask = mask.expand_as(attention_scores)
            except RuntimeError as exc:
                raise ValueError("mask cannot broadcast to score shape") from exc

            # Apply mask: set masked positions to -inf
            if mask.dtype == torch.bool:
                attention_scores = attention_scores.masked_fill(mask, float('-inf'))
            else:
                attention_scores = attention_scores + mask

        # Apply softmax to get attention weights
        # An empty row must also have finite backward values.
        blocked = torch.isneginf(attention_scores).all(dim=-1, keepdim=True)
        safe_scores = attention_scores.masked_fill(blocked, 0.0)
        attention_weights = F.softmax(safe_scores, dim=-1).masked_fill(blocked, 0.0)

        # Apply dropout to attention weights
        if self.dropout is not None:
            attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        # (batch, num_heads, seq_len, src_len) @ (batch, num_heads, src_len, head_dim)
        # -> (batch, num_heads, seq_len, head_dim)
        output = torch.matmul(attention_weights.to(value.dtype), value)

        return output, attention_weights.to(output.dtype)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass of multi-head attention.

        Args:
            query: Shape (batch, seq_len, d_model) or (seq_len, d_model)
            key: Shape (batch, src_len, d_model) or (src_len, d_model)
            value: Shape (batch, src_len, d_model) or (src_len, d_model)
            mask: Optional mask, shape (batch, seq_len, src_len) or (seq_len, src_len)
            return_attention: Whether to return attention weights

        Returns:
            output: Shape matches query input
            attention_weights: (optional) Shape (batch, num_heads, seq_len, src_len)
        """
        # Handle unbatched inputs
        unbatched = False
        if query.dim() == 2:
            unbatched = True
            query = query.unsqueeze(0)
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)

        # Validate input shapes
        if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
            raise ValueError(
                f"Expected 3D tensors (batch, seq_len, d_model), got shapes: "
                f"query={query.shape}, key={key.shape}, value={value.shape}"
            )

        batch_size, seq_len, d_model_q = query.shape
        _, src_len, d_model_k = key.shape
        _, src_len_v, d_model_v = value.shape

        if key.size(0) != batch_size or value.size(0) != batch_size:
            raise ValueError("query, key and value batch sizes must agree")
        if d_model_q != self.d_model:
            raise ValueError(
                f"Query embedding dim ({d_model_q}) doesn't match d_model ({self.d_model})"
            )
        if d_model_k != self.d_model:
            raise ValueError(
                f"Key embedding dim ({d_model_k}) doesn't match d_model ({self.d_model})"
            )
        if d_model_v != self.d_model:
            raise ValueError(
                f"Value embedding dim ({d_model_v}) doesn't match d_model ({self.d_model})"
            )
        if src_len != src_len_v:
            raise ValueError(
                f"Key and Value must have same sequence length, got {src_len} and {src_len_v}"
            )

        # Project Q, K, V
        # (batch, seq_len, d_model) -> (batch, seq_len, inner_dim)
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # Split into multiple heads
        # (batch, seq_len, inner_dim) -> (batch, num_heads, seq_len, head_dim)
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        # Compute attention
        attn_output, attention_weights = self._compute_attention(q, k, v, mask)

        # Merge heads
        # (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, inner_dim)
        attn_output = self._merge_heads(attn_output)

        # Apply output projection if enabled
        if self.out_proj is not None:
            # (batch, seq_len, inner_dim) -> (batch, seq_len, d_model)
            output = self.out_proj(attn_output)
        else:
            output = attn_output

        # Remove batch dimension if input was unbatched
        if unbatched:
            output = output.squeeze(0)
            attention_weights = attention_weights.squeeze(0)

        if return_attention:
            return output, attention_weights.to(output.dtype)
        else:
            return output
