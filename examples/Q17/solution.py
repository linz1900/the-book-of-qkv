"""
Reference Solution: Causal Mask Construction

核心思路：
1. 先构造基础的 causal mask (T, T)
2. 如果有 padding_mask，将其扩展到 (B, T, T) 并合并
3. 添加 num_heads 维度 (B, 1, T, T) 以支持广播

关键点：
- 使用 torch.Tensor.triu_ 高效构造上三角矩阵
- 利用广播机制合并 padding mask
- 避免不必要的内存复制
"""

import torch
import numpy as np


def create_causal_mask(
    seq_len: int,
    padding_mask: torch.Tensor = None,
    device: torch.device = None,
    dtype: torch.dtype = torch.bool,
    *, block_queries: bool = False,
) -> torch.Tensor:
    """
    构造因果注意力掩码，支持 padding mask 合并。

    Args:
        seq_len: 序列长度 T
        padding_mask: 可选的 padding mask，形状 (B, T)，其中 True 表示需要被屏蔽的位置
        device: 目标设备
        dtype: 输出数据类型，默认 torch.bool

    Returns:
        mask: 形状 (B, 1, T, T) 如果提供了 padding_mask，否则 (1, 1, T, T)
              True 表示该位置应该被屏蔽（在注意力计算中会被设为 -inf）
    """
    if type(seq_len) is not int or seq_len < 0:
        raise ValueError("expected a nonnegative integer length")
    if device is None:
        device = padding_mask.device if padding_mask is not None else torch.device("cpu")
    if padding_mask is not None:
        if padding_mask.ndim != 2 or padding_mask.shape[1] != seq_len:
            raise ValueError(f"expected padding_mask with shape [B, {seq_len}]")
        padding_mask = padding_mask.to(device=device, dtype=torch.bool)

    # True blocks a key. Build one causal plane, including for non-Boolean output.
    causal = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool).triu_(1)
    if padding_mask is None:
        return causal[None, None].to(dtype=dtype)

    # Allocate a fresh dense output. A bare expand would alias every example.
    # On CPU, NumPy supplies writable, row-major storage; from_numpy retains it.
    # All mask operations still run in PyTorch, with no device synchronization.
    keys = padding_mask[:, None, :]
    if padding_mask.device.type == "cpu":
        shape = (padding_mask.shape[0], seq_len, seq_len)
        combined = torch.from_numpy(np.empty(shape, dtype=np.bool_))
        torch.bitwise_or(causal, keys, out=combined)
    else:
        combined = causal | keys
    if block_queries:
        combined.logical_or_(padding_mask[:, :, None])
    return combined[:, None].to(dtype=dtype)


def create_causal_mask_v2(
    seq_len: int,
    padding_mask: torch.Tensor = None,
    device: torch.device = None,
    dtype: torch.dtype = torch.bool,
    *, block_queries: bool = False,
) -> torch.Tensor:
    """Compatibility entry point with the same ownership and mask semantics."""
    return create_causal_mask(
        seq_len, padding_mask, device, dtype, block_queries=block_queries
    )


# 辅助函数：将 mask 应用到注意力分数上
def apply_attention_mask(
    attention_scores: torch.Tensor,
    mask: torch.Tensor,
    mask_value: float = -1e9
) -> torch.Tensor:
    """
    将掩码应用到注意力分数上。

    Args:
        attention_scores: 形状 (B, num_heads, T, T)
        mask: 形状 (B, 1, T, T) 或 (1, 1, T, T)，True 表示屏蔽
        mask_value: 屏蔽位置填充的值，默认 -1e9

    Returns:
        masked_scores: 形状 (B, num_heads, T, T)
    """
    # 使用 masked_fill：将 mask 为 True 的位置填充为 mask_value
    if mask_value < torch.finfo(attention_scores.dtype).min:
        mask_value = float("-inf")
    return attention_scores.masked_fill(mask.bool(), mask_value)


if __name__ == "__main__":
    # 测试示例 1: 仅因果掩码
    print("=== 示例 1: 仅因果掩码 ===")
    mask = create_causal_mask(seq_len=4)
    print(f"形状: {mask.shape}")
    print(f"掩码:\n{mask[0, 0]}")

    # 测试示例 2: 因果掩码 + Padding 掩码
    print("\n=== 示例 2: 因果掩码 + Padding 掩码 ===")
    padding_mask = torch.tensor([
        [False, False, False, True],   # 样本1: 最后1个是padding
        [False, False, True, True]     # 样本2: 最后2个是padding
    ])
    mask = create_causal_mask(seq_len=4, padding_mask=padding_mask)
    print(f"形状: {mask.shape}")
    print(f"样本1的掩码:\n{mask[0, 0]}")
    print(f"样本2的掩码:\n{mask[1, 0]}")

    # 测试示例 3: 与注意力分数结合
    print("\n=== 示例 3: 应用到注意力分数 ===")
    batch_size, num_heads, seq_len = 2, 8, 4
    attention_scores = torch.randn(batch_size, num_heads, seq_len, seq_len)

    padding_mask = torch.tensor([
        [False, False, False, True],
        [False, False, True, True]
    ])
    mask = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask)

    masked_scores = apply_attention_mask(attention_scores, mask)
    print(f"原始分数范围: [{attention_scores.min():.2f}, {attention_scores.max():.2f}]")
    print(f"掩码后分数范围: [{masked_scores.min():.2e}, {masked_scores.max():.2f}]")
    print(f"被屏蔽的位置数: {(masked_scores == -1e9).sum()}")
