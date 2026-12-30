"""
Public Test Cases for Causal Mask Construction

这些测试用例对面试者可见，用于验证基本功能。
"""

import torch
import pytest


from solution import create_causal_mask

class TestCausalMaskBasic:
    """基础功能测试"""

    def test_simple_causal_mask(self):
        """测试最简单的因果掩码"""
        mask = create_causal_mask(seq_len=3)

        # 检查形状
        assert mask.shape == (1, 1, 3, 3), f"期望形状 (1, 1, 3, 3)，实际 {mask.shape}"

        # 检查数据类型
        assert mask.dtype == torch.bool, f"期望 dtype 为 torch.bool，实际 {mask.dtype}"

        # 检查因果性质：下三角应该为 False，上三角应该为 True
        expected = torch.tensor([
            [False, True, True],
            [False, False, True],
            [False, False, False]
        ])

        assert torch.all(mask[0, 0] == expected), \
            f"掩码不正确\n期望:\n{expected}\n实际:\n{mask[0, 0]}"

    def test_seq_len_one(self):
        """测试序列长度为 1 的边界情况"""
        mask = create_causal_mask(seq_len=1)

        assert mask.shape == (1, 1, 1, 1)
        assert mask[0, 0, 0, 0] == False, "单个位置应该可以看到自己"

    def test_larger_sequence(self):
        """测试较长序列"""
        seq_len = 5
        mask = create_causal_mask(seq_len=seq_len)

        assert mask.shape == (1, 1, seq_len, seq_len)

        # 验证因果性质
        for i in range(seq_len):
            for j in range(seq_len):
                if j > i:
                    assert mask[0, 0, i, j] == True, \
                        f"位置 ({i}, {j}): 应该屏蔽未来位置"
                else:
                    assert mask[0, 0, i, j] == False, \
                        f"位置 ({i}, {j}): 应该可以看到过去和当前位置"


class TestCausalMaskWithPadding:
    """Padding 掩码测试"""

    def test_padding_mask_basic(self):
        """测试基本的 padding mask 合并"""
        padding_mask = torch.tensor([
            [False, False, True, True]  # 前2个真实，后2个padding
        ])

        mask = create_causal_mask(seq_len=4, padding_mask=padding_mask)

        # 检查形状
        assert mask.shape == (1, 1, 4, 4), f"期望形状 (1, 1, 4, 4)，实际 {mask.shape}"

        # 验证：第3、4列应该全部被屏蔽（padding位置）
        assert torch.all(mask[0, 0, :, 2] == True), "padding 位置应该被完全屏蔽"
        assert torch.all(mask[0, 0, :, 3] == True), "padding 位置应该被完全屏蔽"

        # 验证：前2列仍保持因果性
        assert mask[0, 0, 0, 0] == False, "位置0应该可以看到自己"
        assert mask[0, 0, 1, 0] == False, "位置1应该可以看到位置0"
        assert mask[0, 0, 1, 1] == False, "位置1应该可以看到自己"
        assert mask[0, 0, 0, 1] == True, "位置0不应该看到位置1（未来）"

    def test_padding_mask_batch(self):
        """测试批量 padding mask"""
        padding_mask = torch.tensor([
            [False, False, False, True],   # 样本1: 最后1个padding
            [False, False, True, True]     # 样本2: 最后2个padding
        ])

        mask = create_causal_mask(seq_len=4, padding_mask=padding_mask)

        assert mask.shape == (2, 1, 4, 4)

        # 验证样本1
        assert torch.all(mask[0, 0, :, 3] == True), "样本1: 最后一列应该被屏蔽"
        assert mask[0, 0, 2, 2] == False, "样本1: 位置2应该可以看到自己"

        # 验证样本2
        assert torch.all(mask[1, 0, :, 2] == True), "样本2: 第3列应该被屏蔽"
        assert torch.all(mask[1, 0, :, 3] == True), "样本2: 第4列应该被屏蔽"
        assert mask[1, 0, 1, 1] == False, "样本2: 位置1应该可以看到自己"

    def test_no_padding(self):
        """测试没有 padding 的情况（所有位置都是真实的）"""
        padding_mask = torch.tensor([
            [False, False, False, False],
            [False, False, False, False]
        ])

        mask = create_causal_mask(seq_len=4, padding_mask=padding_mask)

        # 应该与纯因果掩码相同（除了 batch 维度）
        causal_only = create_causal_mask(seq_len=4)

        for b in range(2):
            assert torch.all(mask[b, 0] == causal_only[0, 0]), \
                f"没有 padding 时应该等同于纯因果掩码"

    def test_all_padding(self):
        """测试全部都是 padding 的极端情况"""
        padding_mask = torch.tensor([
            [True, True, True, True]
        ])

        mask = create_causal_mask(seq_len=4, padding_mask=padding_mask)

        # 所有位置都应该被屏蔽
        assert torch.all(mask[0, 0] == True), "全部 padding 时所有位置都应该被屏蔽"


class TestDeviceAndDtype:
    """设备和数据类型测试"""

    def test_default_device(self):
        """测试默认设备"""
        mask = create_causal_mask(seq_len=3)
        # 默认应该在 CPU
        assert mask.device.type == 'cpu'

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
    def test_cuda_device(self):
        """测试 CUDA 设备"""
        device = torch.device('cuda')
        mask = create_causal_mask(seq_len=3, device=device)
        assert mask.device.type == 'cuda'

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
    def test_padding_mask_device_consistency(self):
        """测试 padding_mask 的设备一致性"""
        padding_mask = torch.tensor([[False, False, True, True]], device='cuda')
        mask = create_causal_mask(seq_len=4, padding_mask=padding_mask)

        # 应该与 padding_mask 在同一设备
        assert mask.device.type == 'cuda'

    def test_dtype_parameter(self):
        """测试 dtype 参数"""
        # 测试 bool 类型（默认）
        mask_bool = create_causal_mask(seq_len=3, dtype=torch.bool)
        assert mask_bool.dtype == torch.bool

        # 测试其他类型
        mask_uint8 = create_causal_mask(seq_len=3, dtype=torch.uint8)
        assert mask_uint8.dtype == torch.uint8


class TestBroadcastCompatibility:
    """广播兼容性测试"""

    def test_multihead_attention_broadcast(self):
        """测试与多头注意力的广播兼容性"""
        batch_size, num_heads, seq_len = 2, 8, 5

        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        padding_mask[0, -1] = True  # 第一个样本最后一个位置是 padding
        padding_mask[1, -2:] = True  # 第二个样本最后两个位置是 padding

        mask = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask)

        # 模拟注意力分数
        attention_scores = torch.randn(batch_size, num_heads, seq_len, seq_len)

        # 应该能够直接广播
        try:
            masked_scores = attention_scores.masked_fill(mask, -1e9)
            assert masked_scores.shape == (batch_size, num_heads, seq_len, seq_len)
        except RuntimeError as e:
            pytest.fail(f"广播失败: {e}")

    def test_single_batch_broadcast(self):
        """测试单个 batch 的广播"""
        # 无 padding 的 mask 应该能在多个 batch 间共享
        mask = create_causal_mask(seq_len=4)  # (1, 1, 4, 4)

        batch_size, num_heads = 3, 4
        attention_scores = torch.randn(batch_size, num_heads, 4, 4)

        try:
            masked_scores = attention_scores.masked_fill(mask, -1e9)
            assert masked_scores.shape == (batch_size, num_heads, 4, 4)
        except RuntimeError as e:
            pytest.fail(f"单 batch 广播失败: {e}")


class TestErrorHandling:
    """错误处理测试"""

    def test_mismatched_seq_len(self):
        """测试序列长度不匹配的情况"""
        padding_mask = torch.zeros(2, 5, dtype=torch.bool)  # seq_len = 5

        with pytest.raises(ValueError):
            create_causal_mask(seq_len=4, padding_mask=padding_mask)  # seq_len = 4



"""
Private Evaluation Script for Causal Mask Construction

这些测试用例对面试者不可见，用于全面评估实现质量。
包含性能测试、边界情况、以及实际应用场景。
"""

import torch
import pytest
import time
from typing import Callable


def import_solution():
    """Use the implementation imported above. A missing file must fail collection."""
    return create_causal_mask


class TestCorrectnessAdvanced:
    """高级正确性测试"""

    def test_complex_padding_patterns(self):
        """测试复杂的 padding 模式"""
        create_causal_mask = import_solution()

        # 不同样本有不同的 padding 位置
        padding_mask = torch.tensor([
            [False, False, False, False, False, False],  # 无 padding
            [False, True, False, False, True, True],     # 非连续 padding
            [True, True, True, True, True, True],        # 全部 padding
            [False, False, False, False, False, True],   # 最后一个 padding
        ])

        mask = create_causal_mask(seq_len=6, padding_mask=padding_mask)

        assert mask.shape == (4, 1, 6, 6)

        # 验证样本1（无padding）：应该是纯因果
        expected_causal = torch.triu(torch.ones(6, 6), diagonal=1).bool()
        assert torch.all(mask[0, 0] == expected_causal)

        # 验证样本2（非连续padding）：位置1、4、5应该被完全屏蔽
        assert torch.all(mask[1, 0, :, 1] == True), "位置1是padding，应该被完全屏蔽"
        assert torch.all(mask[1, 0, :, 4] == True), "位置4是padding，应该被完全屏蔽"
        assert torch.all(mask[1, 0, :, 5] == True), "位置5是padding，应该被完全屏蔽"

        # 位置0、2、3不是padding，应该保持因果性
        assert mask[1, 0, 0, 0] == False
        assert mask[1, 0, 2, 2] == False
        assert mask[1, 0, 3, 3] == False
        assert mask[1, 0, 0, 2] == True  # 不能看未来

        # 验证样本3（全部padding）
        assert torch.all(mask[2, 0] == True), "全部padding应该完全屏蔽"

    def test_symmetry_properties(self):
        """测试掩码的对称性属性"""
        create_causal_mask = import_solution()

        seq_len = 10
        mask = create_causal_mask(seq_len=seq_len)

        # 主对角线应该全部为 False（可以看到自己）
        diagonal = torch.diagonal(mask[0, 0], offset=0)
        assert torch.all(diagonal == False), "主对角线应该为 False"

        # 严格上三角应该全部为 True
        upper_tri = mask[0,0][torch.triu_indices(seq_len,seq_len,1).unbind()]
        assert torch.all(upper_tri == True), "上三角应该为 True"

        # 严格下三角应该全部为 False
        lower_tri = mask[0,0][torch.tril_indices(seq_len,seq_len,-1).unbind()]
        assert torch.all(lower_tri == False), "下三角应该为 False"

    def test_attention_score_integration(self):
        """测试与实际注意力分数的集成"""
        create_causal_mask = import_solution()

        batch_size, num_heads, seq_len = 4, 12, 16
        d_k = 64

        # 模拟真实的注意力计算
        Q = torch.randn(batch_size, num_heads, seq_len, d_k)
        K = torch.randn(batch_size, num_heads, seq_len, d_k)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)

        # 创建 padding mask
        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        for i in range(batch_size):
            # 每个样本有不同数量的 padding
            num_padding = i  # 0, 1, 2, 3
            if num_padding > 0:
                padding_mask[i, -num_padding:] = True

        mask = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask)

        # 应用掩码
        masked_scores = scores.masked_fill(mask, -1e9)

        # 验证形状
        assert masked_scores.shape == scores.shape

        # 验证掩码效果
        for b in range(batch_size):
            for h in range(num_heads):
                for i in range(seq_len):
                    for j in range(seq_len):
                        if j > i or padding_mask[b, j]:
                            # 应该被屏蔽
                            assert masked_scores[b, h, i, j] == -1e9, \
                                f"位置 [{b},{h},{i},{j}] 应该被屏蔽"


class TestEdgeCases:
    """边界情况测试"""

    def test_very_long_sequence(self):
        """测试很长的序列"""
        create_causal_mask = import_solution()

        seq_len = 1024
        mask = create_causal_mask(seq_len=seq_len)

        assert mask.shape == (1, 1, seq_len, seq_len)
        assert mask.dtype == torch.bool

        # 抽样验证
        assert mask[0, 0, 0, 0] == False
        assert mask[0, 0, 0, -1] == True
        assert mask[0, 0, -1, -1] == False
        assert mask[0, 0, 100, 200] == True
        assert mask[0, 0, 500, 300] == False

    def test_large_batch_size(self):
        """测试大批量"""
        create_causal_mask = import_solution()

        batch_size, seq_len = 128, 32
        padding_mask = torch.rand(batch_size, seq_len) > 0.8  # 20% padding

        mask = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask)

        assert mask.shape == (batch_size, 1, seq_len, seq_len)

        # 验证每个样本的因果性
        for b in range(min(10, batch_size)):  # 抽样验证
            for i in range(seq_len):
                for j in range(i + 1, seq_len):
                    assert mask[b, 0, i, j] == True, "未来位置应该被屏蔽"

    def test_empty_sequences(self):
        """测试极端短序列"""
        create_causal_mask = import_solution()

        # seq_len = 1
        mask1 = create_causal_mask(seq_len=1)
        assert mask1.shape == (1, 1, 1, 1)
        assert mask1[0, 0, 0, 0] == False

        # seq_len = 2
        mask2 = create_causal_mask(seq_len=2)
        assert mask2.shape == (1, 1, 2, 2)
        expected = torch.tensor([[False, True], [False, False]])
        assert torch.all(mask2[0, 0] == expected)

    def test_single_sample_with_padding(self):
        """测试单样本带 padding"""
        create_causal_mask = import_solution()

        padding_mask = torch.tensor([[False, False, True]])
        mask = create_causal_mask(seq_len=3, padding_mask=padding_mask)

        assert mask.shape == (1, 1, 3, 3)

        expected = torch.tensor([
            [False, True, True],
            [False, False, True],
            [False, False, True]  # 按键列屏蔽
        ])
        assert torch.all(mask[0, 0] == expected)
        # An explicitly disabled padded query also hides its entire row.
        expected[2, :] = True
        both = create_causal_mask(3, padding_mask=padding_mask, block_queries=True)
        assert torch.equal(both[0, 0], expected)


class TestPerformance:
    """性能测试"""

    def test_memory_efficiency(self):
        """测试内存效率"""
        create_causal_mask = import_solution()

        seq_len = 512
        batch_size = 32

        # 记录初始内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')

        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

        # 创建掩码
        mask = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask, device=device)

        # 验证没有创建不必要的中间张量
        expected_size = batch_size * 1 * seq_len * seq_len  # (B, 1, T, T)
        actual_elements = mask.numel()

        assert actual_elements == expected_size, \
            f"掩码大小不符：期望 {expected_size}，实际 {actual_elements}"

    def test_computation_speed(self):
        """测试计算速度"""
        create_causal_mask = import_solution()

        seq_len = 256
        batch_size = 64

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

        # 预热
        for _ in range(3):
            _ = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask, device=device)

        # 计时
        num_iterations = 100
        if device.type == 'cuda':
            torch.cuda.synchronize()

        start_time = time.time()
        for _ in range(num_iterations):
            mask = create_causal_mask(seq_len=seq_len, padding_mask=padding_mask, device=device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
        end_time = time.time()

        avg_time = (end_time - start_time) / num_iterations

        # 应该在合理时间内完成（1ms以内）
        assert avg_time < 0.001, f"创建掩码太慢: {avg_time*1000:.2f}ms"

    def test_no_memory_leak(self):
        """测试内存泄漏"""
        create_causal_mask = import_solution()

        if not torch.cuda.is_available():
            pytest.skip("需要 CUDA 来测试内存泄漏")

        device = torch.device('cuda')
        torch.cuda.empty_cache()

        initial_memory = torch.cuda.memory_allocated(device)

        # 创建和销毁多次
        for _ in range(100):
            padding_mask = torch.zeros(16, 64, dtype=torch.bool, device=device)
            mask = create_causal_mask(seq_len=64, padding_mask=padding_mask, device=device)
            del mask
            del padding_mask

        torch.cuda.empty_cache()
        final_memory = torch.cuda.memory_allocated(device)

        # 内存增长应该很小
        memory_growth = final_memory - initial_memory
        assert memory_growth < 1024 * 1024, f"可能存在内存泄漏: 增长 {memory_growth} bytes"


class TestRobustness:
    """鲁棒性测试"""

    def test_different_dtypes(self):
        """测试不同数据类型"""
        create_causal_mask = import_solution()

        dtypes = [torch.bool, torch.uint8, torch.int32, torch.float32]

        for dtype in dtypes:
            mask = create_causal_mask(seq_len=4, dtype=dtype)
            assert mask.dtype == dtype, f"dtype 应该是 {dtype}"

            # 验证值的正确性（转换为 bool 后）
            mask_bool = mask.bool()
            expected = torch.triu(torch.ones(4, 4), diagonal=1).bool()
            assert torch.all(mask_bool[0, 0] == expected)

    def test_gradient_not_required(self):
        """测试掩码不需要梯度"""
        create_causal_mask = import_solution()

        padding_mask = torch.zeros(2, 5, dtype=torch.bool)
        mask = create_causal_mask(seq_len=5, padding_mask=padding_mask)

        # 掩码不应该需要梯度
        assert not mask.requires_grad, "掩码不应该需要梯度"

    def test_deterministic_output(self):
        """测试输出的确定性"""
        create_causal_mask = import_solution()

        padding_mask = torch.tensor([
            [False, False, True, True],
            [False, True, True, True]
        ])

        # 多次调用应该得到相同结果
        mask1 = create_causal_mask(seq_len=4, padding_mask=padding_mask)
        mask2 = create_causal_mask(seq_len=4, padding_mask=padding_mask)
        mask3 = create_causal_mask(seq_len=4, padding_mask=padding_mask)

        assert torch.all(mask1 == mask2)
        assert torch.all(mask2 == mask3)


class TestRealWorldScenarios:
    """真实场景测试"""

    def test_gpt_style_generation(self):
        """测试 GPT 风格的生成场景"""
        create_causal_mask = import_solution()

        # 模拟批量生成：不同样本有不同长度
        batch_size = 4
        max_len = 20

        # 每个样本的实际长度不同
        actual_lengths = [15, 18, 12, 20]

        # 构造 padding mask
        padding_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for i, length in enumerate(actual_lengths):
            if length < max_len:
                padding_mask[i, length:] = True

        mask = create_causal_mask(seq_len=max_len, padding_mask=padding_mask)

        # 验证每个样本
        for i, length in enumerate(actual_lengths):
            # 真实位置应该遵循因果规则
            for pos in range(length):
                assert mask[i, 0, pos, pos] == False, "应该能看到自己"
                if pos > 0:
                    assert mask[i, 0, pos, pos-1] == False, "应该能看到过去"
                if pos < length - 1:
                    assert mask[i, 0, pos, pos+1] == True, "不能看到未来"

            # padding 位置应该全部屏蔽
            if length < max_len:
                for pad_pos in range(length, max_len):
                    assert torch.all(mask[i, 0, :, pad_pos] == True), \
                        f"padding 位置 {pad_pos} 应该被完全屏蔽"

    def test_bert_style_masked_lm(self):
        """测试 BERT 风格的掩码语言模型（不需要因果掩码，只需 padding）"""
        create_causal_mask = import_solution()

        # 在这种情况下，我们只关心 padding mask
        padding_mask = torch.tensor([
            [False, False, False, False, True, True],
            [False, False, False, False, False, True]
        ])

        mask = create_causal_mask(seq_len=6, padding_mask=padding_mask)

        # 虽然有因果约束，但 padding 屏蔽应该正确
        for b in range(2):
            for i in range(6):
                for j in range(6):
                    if padding_mask[b, j]:
                        assert mask[b, 0, i, j] == True, "padding 应该被屏蔽"


def run_evaluation(verbose: bool = True) -> dict:
    """
    运行完整评估并返回分数。

    Returns:
        dict: 包含各项得分的字典
    """
    results = {
        'correctness_basic': 0,
        'correctness_advanced': 0,
        'edge_cases': 0,
        'performance': 0,
        'robustness': 0,
        'real_world': 0,
        'total': 0
    }

    # 运行测试并统计结果
    test_classes = [
        ('correctness_basic', ['test_case_public.py::TestCausalMaskBasic',
                               'test_case_public.py::TestCausalMaskWithPadding']),
        ('correctness_advanced', ['eval_script_private.py::TestCorrectnessAdvanced']),
        ('edge_cases', ['eval_script_private.py::TestEdgeCases']),
        ('performance', ['eval_script_private.py::TestPerformance']),
        ('robustness', ['eval_script_private.py::TestRobustness']),
        ('real_world', ['eval_script_private.py::TestRealWorldScenarios'])
    ]

    for category, test_paths in test_classes:
        # 这里简化了，实际应该运行 pytest 并解析结果
        if verbose:
            print(f"\n{'='*50}")
            print(f"测试类别: {category}")
            print(f"{'='*50}")

    return results


if __name__ == "__main__":
    # 运行所有私有测试
    pytest.main([__file__, "-v", "--tb=short"])
