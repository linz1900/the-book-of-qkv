"""
Activation Checkpointing Implementation
实现梯度检查点以降低显存占用
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict
from torch.utils.checkpoint import checkpoint


class CheckpointedModel:
    """
    支持 Activation Checkpointing 的模型包装器

    核心思想:
    1. 将模型分成 N 段
    2. 前向时只保存段边界的激活值
    3. 反向时重新计算每段的中间激活

    显存复杂度: O(L/N + N)，最优 N = sqrt(L)
    """

    def __init__(
        self,
        model: nn.Module,
        use_checkpointing: bool = False,
        checkpoint_segments: int = 2
    ):
        """
        Args:
            model: 原始 PyTorch 模型（必须是 nn.Sequential 或可分段的模型）
            use_checkpointing: 是否启用 checkpointing
            checkpoint_segments: 分段数量（段数影响边界存储与重算开销）
        """
        if type(checkpoint_segments) is not int or checkpoint_segments < 1:
            raise ValueError(f"checkpoint_segments must be >= 1, got {checkpoint_segments}")

        self.model = model
        self.use_checkpointing = use_checkpointing
        self.checkpoint_segments = checkpoint_segments

        # 将模型分段
        self.segments = self._split_model_into_segments()

        # 显存统计
        self.memory_stats = {
            'peak_allocated': 0,
            'current_allocated': 0,
            'checkpointing_enabled': use_checkpointing
        }

    def _split_model_into_segments(self) -> List[nn.Sequential]:
        """
        将模型均匀分成若干段

        Returns:
            List of nn.Sequential modules
        """
        # 获取所有层
        if isinstance(self.model, nn.Sequential):
            # Iteration preserves multiple uses of a shared layer.
            layers = list(self.model)
        else:
            # Preserve direct aliases when the caller promises registration order.
            layers = [m for name, m in self.model.named_modules(remove_duplicate=False)
                      if name and "." not in name]
            if not layers:
                raise ValueError(
                    "Model must be nn.Sequential or have children modules. "
                    "For custom models, please convert to nn.Sequential."
                )

        if not layers:
            raise ValueError("Model has no layers to checkpoint")

        num_layers = len(layers)
        if self.checkpoint_segments > num_layers:
            # 段数不能超过层数，自动调整
            self.checkpoint_segments = num_layers

        # 计算每段的层数
        layers_per_segment = num_layers // self.checkpoint_segments
        remainder = num_layers % self.checkpoint_segments

        segments = []
        start_idx = 0

        for i in range(self.checkpoint_segments):
            # 将余数分配到前面的段
            segment_size = layers_per_segment + (1 if i < remainder else 0)
            end_idx = start_idx + segment_size

            segment = nn.Sequential(*layers[start_idx:end_idx])
            segments.append(segment)

            start_idx = end_idx

        return segments

    def _run_segment(self, segment: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
        """
        运行单个段

        Args:
            segment: 要运行的段
            x: 输入张量

        Returns:
            输出张量
        """
        return segment(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播，根据 use_checkpointing 选择不同策略

        Args:
            x: 输入张量

        Returns:
            模型输出
        """
        if not self.use_checkpointing:
            # 不使用 checkpointing，直接运行整个模型
            return self.model(x)

        # 使用 checkpointing
        # 核心思想：对每个段使用 torch.utils.checkpoint.checkpoint
        # 这会在前向时不保存中间激活，在反向时重新计算

        current = x
        for segment in self.segments:
            # Replaying a training BatchNorm would update its buffers twice.
            tracks_batches = any(
                isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
                and layer.training and layer.track_running_stats
                for layer in segment.modules()
            )
            if current.requires_grad and not tracks_batches:
                # 只对需要梯度的张量使用 checkpoint
                # checkpoint 函数会:
                # 1. 前向时不保存中间激活（除了输入和输出）
                # 2. 反向时重新运行前向以计算梯度
                current = checkpoint(self._run_segment, segment, current, use_reentrant=False)
            else:
                # 无需输入梯度或必须避免重复更新时直接运行
                current = self._run_segment(segment, current)

        # 更新显存统计
        self._update_memory_stats()

        return current

    def _update_memory_stats(self):
        """更新显存统计信息"""
        if torch.cuda.is_available():
            current = torch.cuda.memory_allocated()
            peak = torch.cuda.max_memory_allocated()

            self.memory_stats['current_allocated'] = current
            self.memory_stats['peak_allocated'] = max(
                self.memory_stats['peak_allocated'],
                peak
            )

    def get_memory_stats(self) -> Dict[str, float]:
        """
        获取显存使用统计

        Returns:
            {
                'peak_allocated': 峰值显存（bytes）,
                'current_allocated': 当前显存（bytes）,
                'peak_mb': 峰值显存（MB）,
                'current_mb': 当前显存（MB）,
                'checkpointing_enabled': 是否启用 checkpointing
            }
        """
        self._update_memory_stats()

        stats = self.memory_stats.copy()
        stats['peak_mb'] = stats['peak_allocated'] / (1024 * 1024)
        stats['current_mb'] = stats['current_allocated'] / (1024 * 1024)

        return stats

    def reset_memory_stats(self):
        """重置显存统计"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        self.memory_stats['peak_allocated'] = 0
        self.memory_stats['current_allocated'] = 0


def compare_checkpointing_effect(
    model: nn.Module,
    input_tensor: torch.Tensor,
    checkpoint_segments: int = 2
) -> Dict[str, any]:
    """
    比较使用和不使用 checkpointing 的效果

    Args:
        model: 原始模型
        input_tensor: 输入张量
        checkpoint_segments: 检查点分段数

    Returns:
        比较结果字典，包含显存使用和输出差异
    """
    device = next(model.parameters()).device

    # 1. 不使用 checkpointing
    model_no_ckpt = CheckpointedModel(model, use_checkpointing=False)
    model_no_ckpt.reset_memory_stats()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    output_no_ckpt = model_no_ckpt.forward(input_tensor)
    stats_no_ckpt = model_no_ckpt.get_memory_stats()

    # 2. 使用 checkpointing
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model_ckpt = CheckpointedModel(
        model,
        use_checkpointing=True,
        checkpoint_segments=checkpoint_segments
    )
    model_ckpt.reset_memory_stats()

    output_ckpt = model_ckpt.forward(input_tensor)
    stats_ckpt = model_ckpt.get_memory_stats()

    # 3. 计算差异
    output_diff = torch.abs(output_no_ckpt - output_ckpt).max().item()

    memory_saved = stats_no_ckpt['peak_allocated'] - stats_ckpt['peak_allocated']
    memory_reduction_ratio = (
        memory_saved / stats_no_ckpt['peak_allocated']
        if stats_no_ckpt['peak_allocated'] > 0
        else 0
    )

    return {
        'output_difference': output_diff,
        'memory_no_checkpointing_mb': stats_no_ckpt['peak_mb'],
        'memory_with_checkpointing_mb': stats_ckpt['peak_mb'],
        'memory_saved_mb': memory_saved / (1024 * 1024),
        'memory_reduction_ratio': memory_reduction_ratio,
        'outputs_match': output_diff < 1e-6
    }


# 示例使用
if __name__ == "__main__":
    # 创建一个深层 MLP
    layers = []
    input_size = 1024
    hidden_size = 2048
    num_layers = 10

    for i in range(num_layers):
        if i == 0:
            layers.append(nn.Linear(input_size, hidden_size))
        else:
            layers.append(nn.Linear(hidden_size, hidden_size))
        layers.append(nn.ReLU())

    model = nn.Sequential(*layers)

    # 移到 GPU（如果可用）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # 创建输入
    x = torch.randn(32, input_size, device=device, requires_grad=True)

    # 比较效果
    results = compare_checkpointing_effect(model, x, checkpoint_segments=4)

    print("Checkpointing 效果对比:")
    print(f"  输出差异: {results['output_difference']:.2e}")
    print(f"  输出是否一致: {results['outputs_match']}")
    print(f"  不使用 checkpointing 显存: {results['memory_no_checkpointing_mb']:.2f} MB")
    print(f"  使用 checkpointing 显存: {results['memory_with_checkpointing_mb']:.2f} MB")
    print(f"  节省显存: {results['memory_saved_mb']:.2f} MB")
    print(f"  显存降低比例: {results['memory_reduction_ratio']*100:.1f}%")
