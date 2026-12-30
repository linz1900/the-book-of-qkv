"""
RMSNorm Implementation with Comparison to LayerNorm

This module implements Root Mean Square Layer Normalization (RMSNorm),
a simplified variant of LayerNorm used in modern LLMs like LLaMA and T5.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    RMSNorm normalizes the input using only the root mean square (RMS),
    without mean-centering. This is more efficient than LayerNorm while
    maintaining comparable performance.

    Formula: y = x / RMS(x) * weight
    where RMS(x) = sqrt(mean(x^2) + eps)

    Args:
        normalized_shape (int or tuple): Shape of the normalization dimension(s)
        eps (float): Small constant for numerical stability (default: 1e-6)
    """

    def __init__(self, normalized_shape, eps=1e-6):
        super(RMSNorm, self).__init__()

        # Handle both int and tuple inputs
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)

        try:
            self.normalized_shape = tuple(normalized_shape)
        except TypeError as exc:
            raise ValueError("expected a trailing shape or integer") from exc
        import math
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("positive finite epsilon required")
        if not self.normalized_shape or any(type(d) != int or d <= 0 for d in self.normalized_shape):
            raise ValueError("positive trailing dimensions required")
        self.eps = eps

        # Learnable scale parameter (γ in the formula)
        # Initialized to ones, similar to LayerNorm
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x):
        """
        Forward pass of RMSNorm.

        Args:
            x (torch.Tensor): Input tensor of shape (..., *normalized_shape)

        Returns:
            torch.Tensor: Normalized output with same shape as input
        """
        # Validate input shape
        if x.shape[-len(self.normalized_shape):] != self.normalized_shape:
            raise ValueError(
                f"Expected input shape ending with {self.normalized_shape}, "
                f"got {x.shape}"
            )

        # Compute RMS: sqrt(mean(x^2) + eps)
        # We compute over the normalized dimensions (last len(normalized_shape) dims)
        # keepdim=True to allow broadcasting
        dims = tuple(range(-len(self.normalized_shape), 0))

        # Mean of squared values
        if not x.is_floating_point():
            raise TypeError("expected floating-point features")
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        if work.dtype == torch.float32 and not torch.finfo(work.dtype).tiny <= self.eps <= torch.finfo(work.dtype).max:
            # An underflowed epsilon turns a zero row into 0 / 0.
            work = work.double()
        # Divide numerator and denominator by the same positive group
        # scale before squaring. The quotient is independent of that scale,
        # so backward may hold it fixed even at tied absolute maxima.
        root_eps = work.new_tensor(self.eps ** .5)
        maximum = work.detach().abs().amax(dim=dims, keepdim=True)
        scale = torch.maximum(maximum, root_eps)
        scaled = work / scale
        mean_square = scaled.square().mean(dim=dims, keepdim=True)
        rms = torch.sqrt(mean_square + (root_eps / scale).square())
        x_normalized = scaled / rms

        # Scale by learnable weight
        output = x_normalized * self.weight

        return output.to(x.dtype)

    def extra_repr(self):
        """String representation for printing the module."""
        return f'normalized_shape={self.normalized_shape}, eps={self.eps}'


def compare_with_layernorm(input_tensor, normalized_shape=None, eps=1e-6):
    """
    Compare RMSNorm with LayerNorm on the same input.

    This function creates both RMSNorm and LayerNorm layers with the same
    initialization and compares their outputs. This helps understand the
    behavioral differences between the two normalization methods.

    Args:
        input_tensor (torch.Tensor): Input tensor to normalize
        normalized_shape (int or tuple, optional): Shape to normalize over.
            If None, uses the last dimension of input_tensor
        eps (float): Epsilon value for numerical stability

    Returns:
        tuple: (rms_output, layernorm_output)
            - rms_output: Output from RMSNorm
            - layernorm_output: Output from LayerNorm
    """
    # Determine normalized_shape if not provided
    if normalized_shape is None:
        normalized_shape = input_tensor.shape[-1]

    # Handle both int and tuple inputs
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)

    # Create RMSNorm layer
    rms_norm = RMSNorm(normalized_shape=normalized_shape, eps=eps).to(input_tensor)

    # Create LayerNorm layer
    # Note: LayerNorm has both weight (γ) and bias (β) parameters
    layer_norm = nn.LayerNorm(normalized_shape=normalized_shape, eps=eps).to(input_tensor)

    # Initialize both with the same weight for fair comparison
    # This shows the difference is purely algorithmic, not due to initialization
    with torch.no_grad():
        layer_norm.weight.copy_(rms_norm.weight)
        # LayerNorm has bias, initialize to zero
        layer_norm.bias.zero_()

    # Set to evaluation mode to ensure consistent behavior
    rms_norm.eval()
    layer_norm.eval()

    # Compute outputs
    with torch.no_grad():
        rms_output = rms_norm(input_tensor)
        layernorm_output = layer_norm(input_tensor)

    return rms_output, layernorm_output


def analyze_difference(input_tensor, normalized_shape=None, eps=1e-6):
    """
    Analyze the numerical difference between RMSNorm and LayerNorm.

    Args:
        input_tensor (torch.Tensor): Input tensor to analyze
        normalized_shape (int or tuple, optional): Shape to normalize over
        eps (float): Epsilon value for numerical stability

    Returns:
        dict: Dictionary containing analysis results
            - 'rms_output': RMSNorm output
            - 'ln_output': LayerNorm output
            - 'max_abs_diff': Maximum absolute difference
            - 'mean_abs_diff': Mean absolute difference
            - 'relative_diff': Relative difference (as percentage)
    """
    rms_output, ln_output = compare_with_layernorm(
        input_tensor, normalized_shape, eps
    )

    # Compute difference metrics
    abs_diff = torch.abs(rms_output - ln_output)
    max_abs_diff = torch.max(abs_diff).item()
    mean_abs_diff = torch.mean(abs_diff).item()

    # Relative difference (avoid division by zero)
    ln_magnitude = torch.abs(ln_output).mean().item()
    relative_diff = (mean_abs_diff / ln_magnitude * 100) if ln_magnitude > 0 else 0

    return {
        'rms_output': rms_output,
        'ln_output': ln_output,
        'max_abs_diff': max_abs_diff,
        'mean_abs_diff': mean_abs_diff,
        'relative_diff': relative_diff
    }


if __name__ == "__main__":
    # Example usage and demonstration
    print("=" * 60)
    print("RMSNorm vs LayerNorm Comparison")
    print("=" * 60)

    # Example 1: 2D input (batch_size, features)
    print("\nExample 1: 2D Input")
    x_2d = torch.randn(4, 512)
    rms_norm_2d = RMSNorm(512)
    output_2d = rms_norm_2d(x_2d)
    print(f"Input shape: {x_2d.shape}")
    print(f"Output shape: {output_2d.shape}")
    print(f"Output mean: {output_2d.mean():.6f}")
    print(f"Output std: {output_2d.std():.6f}")

    # Example 2: 3D input (batch_size, sequence_length, hidden_dim)
    print("\nExample 2: 3D Input (Typical for Transformers)")
    x_3d = torch.randn(2, 10, 512)
    rms_norm_3d = RMSNorm(512)
    output_3d = rms_norm_3d(x_3d)
    print(f"Input shape: {x_3d.shape}")
    print(f"Output shape: {output_3d.shape}")

    # Example 3: Compare with LayerNorm
    print("\nExample 3: RMSNorm vs LayerNorm")
    x = torch.randn(2, 8, 256)
    analysis = analyze_difference(x, normalized_shape=256)
    print(f"Max absolute difference: {analysis['max_abs_diff']:.6f}")
    print(f"Mean absolute difference: {analysis['mean_abs_diff']:.6f}")
    print(f"Relative difference: {analysis['relative_diff']:.2f}%")

    # Example 4: Gradient computation
    print("\nExample 4: Gradient Computation")
    x = torch.randn(2, 128, requires_grad=True)
    rms_norm = RMSNorm(128)
    output = rms_norm(x)
    loss = output.sum()
    loss.backward()
    print(f"Input gradient shape: {x.grad.shape}")
    print(f"Weight gradient shape: {rms_norm.weight.grad.shape}")
    print(f"Gradients computed successfully!")

    print("\n" + "=" * 60)
