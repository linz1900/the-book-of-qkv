"""
Production-grade implementation of Transformer blocks with different normalization strategies.

This module implements Pre-LN, Post-LN, and Sandwich-LN variants with comprehensive
gradient statistics tracking for training stability analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
import math


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if any(type(a) is not int or a <= 0 for a in (d_model, n_heads)) or d_model % n_heads:
            raise AssertionError("positive model width must be divisible by a positive head count")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Combined Q, K, V projection for efficiency
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for stable training."""
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.qkv_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            x: [batch_size, seq_len, d_model]
            mask: [batch_size, seq_len, seq_len] or broadcastable

        Returns:
            output: [batch_size, seq_len, d_model]
            metrics: Dict with attention statistics
        """
        batch_size, seq_len, _ = x.shape

        # Project and split into Q, K, V
        qkv = self.qkv_proj(x)  # [B, L, 3*d_model]
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, d_k]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        with torch.autocast(device_type=q.device.type, enabled=False):
            if q.dtype in (torch.float16, torch.bfloat16):
                q, k = q.float(), k.float()
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Do not evaluate softmax(-inf, ..., -inf), even in backward.
        blocked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        attn_weights = F.softmax(scores.masked_fill(blocked, 0), dim=-1).masked_fill(blocked, 0)
        probabilities = attn_weights
        attn_weights = self.dropout(probabilities)

        # Attention output
        context = torch.matmul(attn_weights.to(v.dtype), v)  # [B, H, L, d_k]
        context = context.transpose(1, 2).contiguous()  # [B, L, H, d_k]
        context = context.reshape(batch_size, seq_len, self.d_model)

        output = self.out_proj(context)

        # Compute metrics
        metrics = {
            'attn_entropy': self._compute_entropy(probabilities) if probabilities.numel() else 0.0,
            'attn_max_prob': probabilities.max(dim=-1)[0].mean().item() if probabilities.numel() else 0.0,
        }

        return output, metrics

    def _compute_entropy(self, attn_weights: torch.Tensor) -> float:
        """Compute average entropy of attention distributions."""
        # attn_weights: [B, H, L, L]
        entropy = -torch.special.xlogy(attn_weights.float(), attn_weights.float()).sum(dim=-1)
        return entropy.mean().item()


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Kaiming initialization for ReLU activation."""
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]

        Returns:
            output: [batch_size, seq_len, d_model]
        """
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer block supporting multiple normalization strategies.

    Normalization Strategies:
    - 'pre': Pre-LN (more stable, easier to train deep networks)
    - 'post': Post-LN (original Transformer, potentially better final performance)
    - 'sandwich': Sandwich-LN (normalization before and after, most stable)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_strategy: str = 'pre',
        norm_type: str = 'layernorm',
    ):
        super().__init__()
        if norm_strategy not in ['pre', 'post', 'sandwich']:
            raise AssertionError(f"Invalid norm_strategy: {norm_strategy}")

        self.d_model = d_model
        self.norm_strategy = norm_strategy
        self.norm_type = norm_type

        # Core components
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

        # Normalization layers based on strategy
        self._create_norm_layers(norm_type)

        # For gradient tracking
        self.gradient_stats = {}

    def _create_norm_layers(self, norm_type: str):
        """Create normalization layers based on strategy."""
        if norm_type == 'layernorm':
            norm_fn = lambda: nn.LayerNorm(self.d_model, eps=1e-6)
        elif norm_type == 'rmsnorm':
            norm_fn = lambda: RMSNorm(self.d_model, eps=1e-6)
        else:
            raise ValueError(f"Invalid norm_type: {norm_type}")

        if self.norm_strategy == 'pre':
            self.norm1 = norm_fn()
            self.norm2 = norm_fn()
        elif self.norm_strategy == 'post':
            self.norm1 = norm_fn()
            self.norm2 = norm_fn()
        elif self.norm_strategy == 'sandwich':
            self.norm1_pre = norm_fn()
            self.norm1_post = norm_fn()
            self.norm2_pre = norm_fn()
            self.norm2_post = norm_fn()

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Forward pass with selected normalization strategy.

        Args:
            x: [batch_size, seq_len, d_model]
            mask: [batch_size, seq_len, seq_len]

        Returns:
            output: [batch_size, seq_len, d_model]
            metrics: Dict with gradient and activation statistics
        """
        if x.numel() == 0:
            # An empty batch makes reductions undefined. Return explicit zero sentinels.
            return x, dict.fromkeys(("attn_entropy","attn_max_prob",
                "residual_norm_after_attn","residual_norm_after_ff",
                "output_mean","output_std","output_max"), 0.0)
        if self.norm_strategy == 'pre':
            output, metrics = self._forward_pre_ln(x, mask)
        elif self.norm_strategy == 'post':
            output, metrics = self._forward_post_ln(x, mask)
        elif self.norm_strategy == 'sandwich':
            output, metrics = self._forward_sandwich_ln(x, mask)

        # Add activation statistics
        metrics.update(self._compute_activation_stats(output))

        return output, metrics

    def _forward_pre_ln(
        self, x: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Pre-LN: Normalize -> Sublayer -> Residual."""
        metrics = {}

        # Attention block
        residual = x
        x_norm = self.norm1(x)
        attn_out, attn_metrics = self.attention(x_norm, mask)
        attn_out = self.dropout(attn_out)
        x = residual + attn_out

        metrics.update(attn_metrics)
        metrics['residual_norm_after_attn'] = x.norm(dim=-1).mean().item()

        # Feed-forward block
        residual = x
        x_norm = self.norm2(x)
        ff_out = self.feed_forward(x_norm)
        ff_out = self.dropout(ff_out)
        x = residual + ff_out

        metrics['residual_norm_after_ff'] = x.norm(dim=-1).mean().item()

        return x, metrics

    def _forward_post_ln(
        self, x: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Post-LN: Sublayer -> Residual -> Normalize."""
        metrics = {}

        # Attention block
        residual = x
        attn_out, attn_metrics = self.attention(x, mask)
        attn_out = self.dropout(attn_out)
        x = self.norm1(residual + attn_out)

        metrics.update(attn_metrics)
        metrics['residual_norm_after_attn'] = x.norm(dim=-1).mean().item()

        # Feed-forward block
        residual = x
        ff_out = self.feed_forward(x)
        ff_out = self.dropout(ff_out)
        x = self.norm2(residual + ff_out)

        metrics['residual_norm_after_ff'] = x.norm(dim=-1).mean().item()

        return x, metrics

    def _forward_sandwich_ln(
        self, x: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Sandwich-LN: Normalize -> Sublayer -> Normalize -> Residual."""
        metrics = {}

        # Attention block
        residual = x
        x_norm = self.norm1_pre(x)
        attn_out, attn_metrics = self.attention(x_norm, mask)
        attn_out = self.dropout(attn_out)
        attn_out = self.norm1_post(attn_out)
        x = residual + attn_out

        metrics.update(attn_metrics)
        metrics['residual_norm_after_attn'] = x.norm(dim=-1).mean().item()

        # Feed-forward block
        residual = x
        x_norm = self.norm2_pre(x)
        ff_out = self.feed_forward(x_norm)
        ff_out = self.dropout(ff_out)
        ff_out = self.norm2_post(ff_out)
        x = residual + ff_out

        metrics['residual_norm_after_ff'] = x.norm(dim=-1).mean().item()

        return x, metrics

    def _compute_activation_stats(self, x: torch.Tensor) -> Dict[str, float]:
        """Compute activation statistics for monitoring."""
        return {
            'output_mean': x.mean().item(),
            'output_std': x.std(correction=0).item(),
            'output_max': x.abs().max().item(),
        }

    def register_gradient_hooks(self):
        """Register hooks to track gradient statistics."""
        def make_hook(name):
            def hook(grad):
                if grad is not None:
                    self.gradient_stats[name] = {
                        'norm': grad.norm().item(),
                        'mean': grad.mean().item(),
                        'std': grad.std(correction=0).item(),
                    }
                return grad
            return hook

        # Register hooks on key parameters
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(make_hook(name))


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (more efficient than LayerNorm)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]

        Returns:
            normalized: [batch_size, seq_len, d_model]
        """
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        radius = work.new_tensor(self.eps ** 0.5)
        scale = torch.maximum(work.detach().abs().amax(-1, keepdim=True), radius)
        unit = work / scale
        rms = torch.sqrt(unit.square().mean(-1, keepdim=True) + (radius / scale).square())
        return (self.weight * (unit / rms)).to(x.dtype)


def create_causal_mask(seq_len: int, device: str = 'cpu') -> torch.Tensor:
    """Create causal mask for autoregressive modeling."""
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]


def compare_normalization_strategies(
    blocks: List[TransformerBlock],
    x: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    num_steps: int = 100,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Compare training dynamics of different normalization strategies.

    Args:
        blocks: List of TransformerBlock with different strategies
        x: Input tensor [batch_size, seq_len, d_model]
        mask: Attention mask
        num_steps: Number of training steps to simulate

    Returns:
        comparison: Dict mapping strategy to metrics over time
    """
    import torch.optim as optim

    results = {}

    for block in blocks:
        strategy = block.norm_strategy
        block.train()
        block.register_gradient_hooks()

        optimizer = optim.Adam(block.parameters(), lr=1e-4)

        metrics_history = {
            'loss': [],
            'grad_norm': [],
            'output_std': [],
        }

        for step in range(num_steps):
            optimizer.zero_grad()

            # Forward pass
            output, metrics = block(x, mask)

            # Simple reconstruction loss
            loss = F.mse_loss(output, x)

            # Backward pass
            loss.backward()

            # Collect gradient norms
            total_grad_norm = 0.0
            for param in block.parameters():
                if param.grad is not None:
                    total_grad_norm += param.grad.norm().item() ** 2
            total_grad_norm = math.sqrt(total_grad_norm)

            optimizer.step()

            # Record metrics
            metrics_history['loss'].append(loss.item())
            metrics_history['grad_norm'].append(total_grad_norm)
            metrics_history['output_std'].append(metrics['output_std'])

        results[strategy] = metrics_history

    return results


def analyze_gradient_flow(
    block: TransformerBlock,
    x: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Analyze gradient flow through the transformer block.

    Args:
        block: TransformerBlock instance
        x: Input tensor
        mask: Attention mask

    Returns:
        analysis: Dict with gradient flow metrics
    """
    block.train()
    block.zero_grad()

    # Forward pass
    output, _ = block(x, mask)

    # Uniform channel weights annihilate a freshly initialized final
    # LayerNorm. Probe a direction with unequal channel coefficients.
    probe = torch.linspace(-1., 1., output.size(-1), device=output.device, dtype=output.dtype)
    loss = (output * probe).sum()

    # Backward pass
    loss.backward()

    # Analyze gradients
    analysis = {}
    for name, param in block.named_parameters():
        if param.grad is not None:
            analysis[f'{name}_grad_norm'] = param.grad.norm().item()
            analysis[f'{name}_grad_mean'] = param.grad.mean().item()
            analysis[f'{name}_grad_std'] = param.grad.std(correction=0).item()

    return analysis


if __name__ == '__main__':
    # Example usage
    batch_size, seq_len, d_model = 4, 64, 256
    n_heads, d_ff = 8, 1024

    # Create blocks with different strategies
    block_pre = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='pre')
    block_post = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='post')
    block_sandwich = TransformerBlock(d_model, n_heads, d_ff, norm_strategy='sandwich')

    # Create input
    x = torch.randn(batch_size, seq_len, d_model)
    mask = create_causal_mask(seq_len)

    # Forward pass
    print("Pre-LN:")
    output_pre, metrics_pre = block_pre(x, mask)
    print(f"  Output shape: {output_pre.shape}")
    print(f"  Metrics: {metrics_pre}")

    print("\nPost-LN:")
    output_post, metrics_post = block_post(x, mask)
    print(f"  Output shape: {output_post.shape}")
    print(f"  Metrics: {metrics_post}")

    print("\nSandwich-LN:")
    output_sandwich, metrics_sandwich = block_sandwich(x, mask)
    print(f"  Output shape: {output_sandwich.shape}")
    print(f"  Metrics: {metrics_sandwich}")

    # Compare strategies
    print("\nComparing normalization strategies...")
    comparison = compare_normalization_strategies(
        [block_pre, block_post, block_sandwich], x, mask, num_steps=50
    )

    for strategy, metrics in comparison.items():
        print(f"\n{strategy.upper()}:")
        print(f"  Final loss: {metrics['loss'][-1]:.6f}")
        print(f"  Avg grad norm: {sum(metrics['grad_norm'])/len(metrics['grad_norm']):.6f}")
        print(f"  Final output std: {metrics['output_std'][-1]:.6f}")
