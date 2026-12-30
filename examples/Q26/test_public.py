"""
Public Test Cases for Activation Checkpointing
公开测试用例 - 验证基本功能
"""

import torch
import torch.nn as nn
import pytest
from solution import CheckpointedModel, compare_checkpointing_effect


class TestBasicFunctionality:
    """测试基本功能"""

    def test_simple_mlp_output_consistency(self):
        """测试简单 MLP 的输出一致性"""
        # 创建 3 层 MLP
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )

        x = torch.randn(4, 10, requires_grad=True)

        # 不使用 checkpointing
        model_no_ckpt = CheckpointedModel(model, use_checkpointing=False)
        output_no_ckpt = model_no_ckpt.forward(x)

        # 使用 checkpointing
        model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
        output_ckpt = model_ckpt.forward(x)

        # 验证输出一致
        diff = torch.abs(output_no_ckpt - output_ckpt).max().item()
        assert diff < 1e-6, f"输出差异过大: {diff}"

    def test_gradient_consistency(self):
        """测试梯度一致性"""
        model = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 4)
        )

        x = torch.randn(2, 8, requires_grad=True)
        target = torch.randn(2, 4)

        # 不使用 checkpointing
        model_no_ckpt = CheckpointedModel(model, use_checkpointing=False)
        output_no_ckpt = model_no_ckpt.forward(x)
        loss_no_ckpt = ((output_no_ckpt - target) ** 2).mean()
        loss_no_ckpt.backward()
        grad_no_ckpt = x.grad.clone()

        # 重置梯度
        x.grad = None

        # 使用 checkpointing
        model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
        output_ckpt = model_ckpt.forward(x)
        loss_ckpt = ((output_ckpt - target) ** 2).mean()
        loss_ckpt.backward()
        grad_ckpt = x.grad.clone()

        # 验证梯度一致
        grad_diff = torch.abs(grad_no_ckpt - grad_ckpt).max().item()
        assert grad_diff < 1e-6, f"梯度差异过大: {grad_diff}"

    def test_different_segment_numbers(self):
        """测试不同分段数的一致性"""
        model = nn.Sequential(
            nn.Linear(5, 10),
            nn.ReLU(),
            nn.Linear(10, 10),
            nn.ReLU(),
            nn.Linear(10, 10),
            nn.ReLU(),
            nn.Linear(10, 3)
        )

        x = torch.randn(2, 5)

        # 基准输出
        baseline = model(x)

        # 测试不同分段数
        for segments in [1, 2, 3, 4]:
            model_ckpt = CheckpointedModel(
                model,
                use_checkpointing=True,
                checkpoint_segments=segments
            )
            output = model_ckpt.forward(x)
            diff = torch.abs(baseline - output).max().item()
            assert diff < 1e-6, f"分段数={segments} 时输出差异过大: {diff}"


class TestMemoryReduction:
    """测试显存降低效果"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
    def test_memory_reduction_deep_network(self):
        """测试深层网络的显存降低"""
        # 创建较深的网络
        layers = []
        for i in range(12):
            layers.append(nn.Linear(512, 512))
            layers.append(nn.ReLU())

        model = nn.Sequential(*layers).cuda()
        x = torch.randn(16, 512, device='cuda', requires_grad=True)

        results = compare_checkpointing_effect(model, x, checkpoint_segments=4)

        # 验证输出一致
        assert results['outputs_match'], "输出不一致"

        # 验证显存降低（至少 20%，实际应该更多）
        assert results['memory_reduction_ratio'] > 0.2, \
            f"显存降低不足: {results['memory_reduction_ratio']*100:.1f}%"

        print(f"\n显存降低测试:")
        print(f"  无 checkpointing: {results['memory_no_checkpointing_mb']:.2f} MB")
        print(f"  有 checkpointing: {results['memory_with_checkpointing_mb']:.2f} MB")
        print(f"  降低比例: {results['memory_reduction_ratio']*100:.1f}%")


class TestEdgeCases:
    """测试边界情况"""

    def test_single_layer_model(self):
        """测试单层模型"""
        model = nn.Sequential(nn.Linear(5, 3))
        x = torch.randn(2, 5)

        model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=1)
        output = model_ckpt.forward(x)

        baseline = model(x)
        diff = torch.abs(baseline - output).max().item()
        assert diff < 1e-6

    def test_no_grad_input(self):
        """测试不需要梯度的输入"""
        model = nn.Sequential(
            nn.Linear(5, 10),
            nn.ReLU(),
            nn.Linear(10, 3)
        )

        x = torch.randn(2, 5, requires_grad=False)

        model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
        output = model_ckpt.forward(x)

        baseline = model(x)
        diff = torch.abs(baseline - output).max().item()
        assert diff < 1e-6

    def test_segments_exceed_layers(self):
        """测试分段数超过层数的情况"""
        model = nn.Sequential(
            nn.Linear(5, 10),
            nn.ReLU(),
            nn.Linear(10, 3)
        )

        # 分段数超过层数，应该自动调整
        model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=10)

        # 应该自动调整为 3（层数）
        assert len(model_ckpt.segments) == 3

        x = torch.randn(2, 5)
        output = model_ckpt.forward(x)

        baseline = model(x)
        diff = torch.abs(baseline - output).max().item()
        assert diff < 1e-6

    def test_invalid_segments(self):
        """测试无效的分段数"""
        model = nn.Sequential(nn.Linear(5, 3))

        with pytest.raises(ValueError):
            CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=0)

        with pytest.raises(ValueError):
            CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=-1)


class TestMemoryStats:
    """测试显存统计功能"""

    def test_get_memory_stats(self):
        """测试获取显存统计"""
        model = nn.Sequential(
            nn.Linear(5, 10),
            nn.ReLU(),
            nn.Linear(10, 3)
        )

        model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
        x = torch.randn(2, 5)

        # 运行前向传播
        _ = model_ckpt.forward(x)

        # 获取统计
        stats = model_ckpt.get_memory_stats()

        # 验证统计信息存在
        assert 'peak_allocated' in stats
        assert 'current_allocated' in stats
        assert 'peak_mb' in stats
        assert 'current_mb' in stats
        assert 'checkpointing_enabled' in stats

        assert stats['checkpointing_enabled'] is True

    def test_reset_memory_stats(self):
        """测试重置显存统计"""
        model = nn.Sequential(nn.Linear(5, 3))
        model_ckpt = CheckpointedModel(model, use_checkpointing=True)

        # 运行并重置
        x = torch.randn(2, 5)
        _ = model_ckpt.forward(x)

        model_ckpt.reset_memory_stats()
        stats = model_ckpt.get_memory_stats()

        # CPU 模式下应该是 0
        if not torch.cuda.is_available():
            assert stats['peak_allocated'] == 0


class TestComparison:
    """测试比较函数"""

    def test_compare_function(self):
        """测试 compare_checkpointing_effect 函数"""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )

        x = torch.randn(4, 10, requires_grad=True)

        results = compare_checkpointing_effect(model, x, checkpoint_segments=2)

        # 验证所有必需的键存在
        required_keys = [
            'output_difference',
            'memory_no_checkpointing_mb',
            'memory_with_checkpointing_mb',
            'memory_saved_mb',
            'memory_reduction_ratio',
            'outputs_match'
        ]

        for key in required_keys:
            assert key in results, f"缺少键: {key}"

        # 验证输出一致
        assert results['outputs_match'], "输出应该一致"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
