"""
Numerically Stable Softmax Implementation

This implementation uses the max subtraction trick to prevent overflow/underflow:
    softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))

Key insights:
1. Subtracting max(x) ensures largest value becomes 0, preventing overflow
2. For fp16, we promote to fp32 for computation to avoid precision loss
3. We handle edge cases: empty, single value, all identical values
"""

import numpy as np
from typing import Union


def stable_softmax(
    x: np.ndarray,
    axis: int = -1,
    dtype: Union[type, np.dtype] = None
) -> np.ndarray:
    """
    Compute numerically stable softmax using the max subtraction trick.

    The standard softmax exp(x_i) / sum(exp(x_j)) suffers from:
    - Overflow when x_i is large (e.g., exp(1000) = inf)
    - Underflow when x_i is very negative (e.g., exp(-1000) = 0)

    Solution: softmax(x) = softmax(x - max(x))
    This works because:
        exp(x_i - max) / sum(exp(x_j - max)) = exp(x_i) / sum(exp(x_j))

    Args:
        x: Input array of any shape
        axis: Axis along which to compute softmax (default: -1)
        dtype: Optional output dtype (fp16/fp32/fp64)
               If None, uses input dtype for fp32/fp64, promotes fp16 to fp32

    Returns:
        Softmax probabilities of same shape as input

    Raises:
        ValueError: If input is empty or axis is invalid
    """
    if x.size == 0:
        raise ValueError("Cannot compute softmax of empty array")

    # Determine computation dtype
    input_dtype = x.dtype
    if input_dtype.kind in "uib":
        x = x.astype(np.float64)
        input_dtype = x.dtype
    output_dtype = np.dtype(dtype) if dtype is not None else np.result_type(input_dtype, np.float32)
    if input_dtype.kind != "f" or output_dtype.kind != "f":
        raise ValueError("floating point input and output required")
    if np.isneginf(x).all(axis=axis).any():
        raise ValueError("a row of all negative infinities has no valid score")

    # For fp16 input, promote to fp32 for computation to avoid precision loss
    if input_dtype == np.float16:
        compute_dtype = np.float32
    else:
        compute_dtype = input_dtype

    # Convert to computation dtype
    x_compute = x.astype(compute_dtype)

    # Max subtraction trick: subtract max to prevent overflow
    # keepdims=True ensures broadcasting works correctly
    x_max = np.max(x_compute, axis=axis, keepdims=True)
    # NaN propagates within its row. Equal positive infinities share the mass.
    with np.errstate(invalid="ignore"):
        x_shifted = x_compute - x_max
    x_shifted = np.where(np.isposinf(x_max), np.where(np.isposinf(x_compute),0.,-np.inf), x_shifted)

    # Compute exp(x - max(x))
    # After subtraction, largest value is 0, so exp(0) = 1 (no overflow)
    # Very negative entries can underflow, but exp(0) still supplies unit mass.
    exp_x = np.exp(x_shifted)

    # Compute sum of exponentials
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)

    # At least one element per row is exactly exp(0).
    result = exp_x / sum_exp

    # Convert to output dtype
    result = result.astype(output_dtype)

    return result


def stable_softmax_with_temperature(
    x: np.ndarray,
    temperature: float = 1.0,
    axis: int = -1,
    dtype: Union[type, np.dtype] = None
) -> np.ndarray:
    """
    Softmax with temperature scaling for controlling output distribution sharpness.

    Higher temperature (>1): More uniform distribution
    Lower temperature (<1): Sharper distribution (more confident)

    Args:
        x: Input array
        temperature: Temperature parameter (must be > 0)
        axis: Axis along which to compute softmax
        dtype: Optional output dtype

    Returns:
        Temperature-scaled softmax probabilities

    Raises:
        ValueError: If temperature <= 0
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    # Scale by temperature before applying softmax
    if x.size == 0:
        raise ValueError("cannot scale an empty input")
    # A valid Python float can round to zero when used as an FP32 divisor.
    # Preserve the requested result dtype independently of working precision.
    out = dtype if dtype is not None else (
        np.float64 if x.dtype.kind in "uib" else np.result_type(x.dtype, np.float32))
    work = x.astype(np.result_type(x.dtype, np.float64, np.asarray(temperature).dtype))
    shift = work.max(axis=axis, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        center = np.where(np.isfinite(shift), shift, 0)
        difference = work - center
        x_scaled = difference / temperature
        # A difference of two finite scores can overflow even though the
        # difference divided by T is representable. Reorder only these terms.
        overflow = np.isfinite(work) & np.isneginf(difference)
        if np.any(overflow):
            x_scaled = np.where(overflow, work / temperature - center / temperature, x_scaled)
        # Handle positive-infinity ties before finite scores can overflow.
        x_scaled = np.where(np.isposinf(shift),
                            np.where(np.isposinf(work), 0., -np.inf), x_scaled)
    return stable_softmax(x_scaled, axis=axis, dtype=out)


def log_softmax(
    x: np.ndarray,
    axis: int = -1,
    dtype: Union[type, np.dtype] = None
) -> np.ndarray:
    """
    Compute log(softmax(x)) in a numerically stable way.

    Useful for cross-entropy loss computation:
        loss = -sum(y_true * log_softmax(y_pred))

    This is more stable than computing log(softmax(x)) separately.

    Args:
        x: Input array
        axis: Axis along which to compute log softmax
        dtype: Optional output dtype

    Returns:
        Log probabilities of same shape as input
    """
    if x.size == 0:
        raise ValueError("Cannot compute log_softmax of empty array")

    # Determine dtypes
    input_dtype = x.dtype
    if input_dtype.kind in "uib":
        x = x.astype(np.float64)
        input_dtype = x.dtype
    output_dtype = np.dtype(dtype) if dtype is not None else np.result_type(input_dtype, np.float32)
    if input_dtype.kind != "f" or output_dtype.kind != "f":
        raise ValueError("floating point input and output required")
    if np.isneginf(x).all(axis=axis).any():
        raise ValueError("a row of all negative infinities has no valid score")
    compute_dtype = np.float32 if input_dtype == np.float16 else input_dtype

    x_compute = x.astype(compute_dtype)

    # Max subtraction trick
    x_max = np.max(x_compute, axis=axis, keepdims=True)
    # NaN propagates within its row. Equal positive infinities share the mass.
    with np.errstate(invalid="ignore"):
        x_shifted = x_compute - x_max
    x_shifted = np.where(np.isposinf(x_max), np.where(np.isposinf(x_compute),0.,-np.inf), x_shifted)

    # log(softmax(x)) = x - max(x) - log(sum(exp(x - max(x))))
    sum_exp = np.sum(np.exp(x_shifted), axis=axis, keepdims=True)
    log_sum_exp = np.log(sum_exp)

    result = x_shifted - log_sum_exp
    result = result.astype(output_dtype)

    return result


if __name__ == "__main__":
    # Demonstration of numerical stability
    print("=== Numerically Stable Softmax Demo ===\n")

    # Example 1: Normal values
    print("Example 1: Normal values")
    x = np.array([1.0, 2.0, 3.0])
    result = stable_softmax(x)
    print(f"Input: {x}")
    print(f"Output: {result}")
    print(f"Sum: {result.sum()}\n")

    # Example 2: Large values (naive softmax would overflow)
    print("Example 2: Large values (1000, 1001, 1002)")
    x = np.array([1000.0, 1001.0, 1002.0])
    result = stable_softmax(x)
    print(f"Input: {x}")
    print(f"Output: {result}")
    print(f"Sum: {result.sum()}")
    print(f"Note: Same pattern as Example 1 (shift-invariant)\n")

    # Example 3: Very negative values (naive softmax would underflow)
    print("Example 3: Very negative values (-1000, -999, -998)")
    x = np.array([-1000.0, -999.0, -998.0])
    result = stable_softmax(x)
    print(f"Input: {x}")
    print(f"Output: {result}")
    print(f"Sum: {result.sum()}\n")

    # Example 4: FP16 edge cases
    print("Example 4: FP16 extreme values")
    x = np.array([65000.0, 65001.0, 65002.0], dtype=np.float16)
    result = stable_softmax(x, dtype=np.float16)
    print(f"Input (fp16): {x}")
    print(f"Output (fp16): {result}")
    print(f"Sum: {result.sum()}")
    print(f"No overflow!\n")

    # Example 5: Batched input
    print("Example 5: Batched input (2x3 matrix)")
    x = np.array([[1.0, 2.0, 3.0],
                  [1000.0, 1001.0, 1002.0]])
    result = stable_softmax(x, axis=1)
    print(f"Input:\n{x}")
    print(f"Output:\n{result}")
    print(f"Row sums: {result.sum(axis=1)}\n")

    # Example 6: Temperature scaling
    print("Example 6: Temperature scaling")
    x = np.array([1.0, 2.0, 3.0])
    print(f"Input: {x}")
    print(f"T=1.0 (normal): {stable_softmax_with_temperature(x, temperature=1.0)}")
    print(f"T=0.5 (sharp): {stable_softmax_with_temperature(x, temperature=0.5)}")
    print(f"T=2.0 (smooth): {stable_softmax_with_temperature(x, temperature=2.0)}\n")

    # Example 7: Log softmax
    print("Example 7: Log softmax")
    x = np.array([1.0, 2.0, 3.0])
    log_probs = log_softmax(x)
    print(f"Input: {x}")
    print(f"Log probabilities: {log_probs}")
    print(f"Verification: exp(log_probs) = {np.exp(log_probs)}")
