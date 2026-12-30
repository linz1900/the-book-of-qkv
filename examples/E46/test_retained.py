"""Tests adapted for pytest from Q26, eval_script_private.py.
JonnesLin / mle-leetcode · © 2026 MLE-Leetcode Contributors.
https://github.com/JonnesLin/mle-leetcode/tree/490385044b103e4dd599150183e14b05d00c9ab3
CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/
Merged for local use, omitting standalone runners and superseded cases.
Test outcomes use assertions instead of returned metrics.
"""

import os
import pytest


# eval_script_private.py
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
import traceback
from solution import CheckpointedModel, compare_checkpointing_effect


class ActivationCheckpointingEvaluator:
    """Activation Checkpointing 实现评估器"""

    def test_output_consistency_simple(self) -> float:
        """测试简单网络的输出一致性"""
        try:
            model = nn.Sequential(nn.Linear(20, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 10))
            x = torch.randn(8, 20, requires_grad=True)
            model_no_ckpt = CheckpointedModel(model, use_checkpointing=False)
            output_no_ckpt = model_no_ckpt.forward(x)
            model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
            output_ckpt = model_ckpt.forward(x)
            diff = torch.abs(output_no_ckpt - output_ckpt).max().item()
            if diff < 1e-06:
                print(f'  ✓ 简单网络输出一致性: PASS (差异={diff:.2e})')
                return 10.0
            elif diff < 0.0001:
                print(f'  △ 简单网络输出一致性: 部分通过 (差异={diff:.2e})')
                return 5.0
            else:
                print(f'  ✗ 简单网络输出一致性: FAIL (差异={diff:.2e})')
                return 0.0
        except Exception as e:
            print(f'  ✗ 简单网络输出一致性: ERROR - {str(e)}')
            traceback.print_exc()
            return 0.0

    def test_output_consistency_complex(self) -> float:
        """测试复杂网络的输出一致性"""
        try:
            layers = []
            for i in range(8):
                layers.append(nn.Linear(128, 128))
                layers.append(nn.BatchNorm1d(128))
                layers.append(nn.ReLU())
            layers.append(nn.Linear(128, 10))
            model = nn.Sequential(*layers)
            model.train()
            x = torch.randn(16, 128, requires_grad=True)
            model_no_ckpt = CheckpointedModel(model, use_checkpointing=False)
            output_no_ckpt = model_no_ckpt.forward(x)
            model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=4)
            output_ckpt = model_ckpt.forward(x)
            diff = torch.abs(output_no_ckpt - output_ckpt).max().item()
            if diff < 1e-05:
                print(f'  ✓ 复杂网络输出一致性: PASS (差异={diff:.2e})')
                return 10.0
            elif diff < 0.001:
                print(f'  △ 复杂网络输出一致性: 部分通过 (差异={diff:.2e})')
                return 5.0
            else:
                print(f'  ✗ 复杂网络输出一致性: FAIL (差异={diff:.2e})')
                return 0.0
        except Exception as e:
            print(f'  ✗ 复杂网络输出一致性: ERROR - {str(e)}')
            traceback.print_exc()
            return 0.0

    def test_gradient_correctness(self) -> float:
        """测试梯度计算正确性"""
        try:
            model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8))
            x = torch.randn(4, 16, requires_grad=True)
            target = torch.randn(4, 8)
            model_no_ckpt = CheckpointedModel(model, use_checkpointing=False)
            output_no_ckpt = model_no_ckpt.forward(x)
            loss_no_ckpt = ((output_no_ckpt - target) ** 2).mean()
            loss_no_ckpt.backward()
            grad_no_ckpt = x.grad.clone()
            param_grads_no_ckpt = [p.grad.clone() for p in model.parameters() if p.grad is not None]
            x.grad = None
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = None
            model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
            output_ckpt = model_ckpt.forward(x)
            loss_ckpt = ((output_ckpt - target) ** 2).mean()
            loss_ckpt.backward()
            grad_ckpt = x.grad.clone()
            param_grads_ckpt = [p.grad.clone() for p in model.parameters() if p.grad is not None]
            input_grad_diff = torch.abs(grad_no_ckpt - grad_ckpt).max().item()
            max_param_grad_diff = 0.0
            for g1, g2 in zip(param_grads_no_ckpt, param_grads_ckpt):
                diff = torch.abs(g1 - g2).max().item()
                max_param_grad_diff = max(max_param_grad_diff, diff)
            max_grad_diff = max(input_grad_diff, max_param_grad_diff)
            if max_grad_diff < 1e-06:
                print(f'  ✓ 梯度计算正确性: PASS (最大差异={max_grad_diff:.2e})')
                return 10.0
            elif max_grad_diff < 0.0001:
                print(f'  △ 梯度计算正确性: 部分通过 (最大差异={max_grad_diff:.2e})')
                return 5.0
            else:
                print(f'  ✗ 梯度计算正确性: FAIL (最大差异={max_grad_diff:.2e})')
                return 0.0
        except Exception as e:
            print(f'  ✗ 梯度计算正确性: ERROR - {str(e)}')
            traceback.print_exc()
            return 0.0

    def test_multiple_segments(self) -> float:
        """测试多种分段数的一致性"""
        try:
            model = nn.Sequential(*[layer for i in range(6) for layer in [nn.Linear(64, 64), nn.ReLU()]])
            x = torch.randn(8, 64)
            baseline = model(x)
            segment_options = [1, 2, 3, 4, 6]
            max_diff = 0.0
            for segments in segment_options:
                model_ckpt = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=segments)
                output = model_ckpt.forward(x)
                diff = torch.abs(baseline - output).max().item()
                max_diff = max(max_diff, diff)
            if max_diff < 1e-06:
                print(f'  ✓ 多分段一致性: PASS (最大差异={max_diff:.2e})')
                return 10.0
            elif max_diff < 0.0001:
                print(f'  △ 多分段一致性: 部分通过 (最大差异={max_diff:.2e})')
                return 5.0
            else:
                print(f'  ✗ 多分段一致性: FAIL (最大差异={max_diff:.2e})')
                return 0.0
        except Exception as e:
            print(f'  ✗ 多分段一致性: ERROR - {str(e)}')
            traceback.print_exc()
            return 0.0

    def test_memory_reduction_medium(self) -> float:
        """测试中等网络的显存降低"""
        try:
            layers = []
            for i in range(8):
                layers.append(nn.Linear(512, 512))
                layers.append(nn.ReLU())
            model = nn.Sequential(*layers).cuda()
            x = torch.randn(32, 512, device='cuda', requires_grad=True)
            results = compare_checkpointing_effect(model, x, checkpoint_segments=4)
            if not results['outputs_match']:
                print(f'  ✗ 中等网络显存降低: 输出不一致')
                return 0.0
            ratio = results['memory_reduction_ratio']
            if ratio >= 0.5:
                print(f'  ✓ 中等网络显存降低: 优秀 (降低 {ratio * 100:.1f}%)')
                return 15.0
            elif ratio >= 0.3:
                print(f'  ✓ 中等网络显存降低: 良好 (降低 {ratio * 100:.1f}%)')
                return 10.0
            elif ratio >= 0.2:
                print(f'  △ 中等网络显存降低: 及格 (降低 {ratio * 100:.1f}%)')
                return 5.0
            else:
                print(f'  ✗ 中等网络显存降低: 不足 (仅降低 {ratio * 100:.1f}%)')
                return 0.0
        except Exception as e:
            print(f'  ✗ 中等网络显存降低: ERROR - {str(e)}')
            traceback.print_exc()
            return 0.0

    def test_memory_reduction_deep(self) -> float:
        """测试深层网络的显存降低"""
        try:
            layers = []
            for i in range(16):
                layers.append(nn.Linear(1024, 1024))
                layers.append(nn.ReLU())
            model = nn.Sequential(*layers).cuda()
            x = torch.randn(16, 1024, device='cuda', requires_grad=True)
            results = compare_checkpointing_effect(model, x, checkpoint_segments=8)
            if not results['outputs_match']:
                print(f'  ✗ 深层网络显存降低: 输出不一致')
                return 0.0
            ratio = results['memory_reduction_ratio']
            if ratio >= 0.6:
                print(f'  ✓ 深层网络显存降低: 优秀 (降低 {ratio * 100:.1f}%)')
                return 15.0
            elif ratio >= 0.4:
                print(f'  ✓ 深层网络显存降低: 良好 (降低 {ratio * 100:.1f}%)')
                return 10.0
            elif ratio >= 0.3:
                print(f'  △ 深层网络显存降低: 及格 (降低 {ratio * 100:.1f}%)')
                return 5.0
            else:
                print(f'  ✗ 深层网络显存降低: 不足 (仅降低 {ratio * 100:.1f}%)')
                return 0.0
        except Exception as e:
            print(f'  ✗ 深层网络显存降低: ERROR - {str(e)}')
            traceback.print_exc()
            return 0.0

    def test_interface_design(self) -> float:
        """测试接口设计"""
        score = 0.0
        try:
            model = nn.Sequential(nn.Linear(5, 3))
            ckpt_model = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=1)
            if hasattr(ckpt_model, 'forward'):
                score += 3.0
            if hasattr(ckpt_model, 'get_memory_stats'):
                score += 3.0
            try:
                x = torch.randn(2, 5)
                results = compare_checkpointing_effect(model, x, checkpoint_segments=1)
                if isinstance(results, dict) and 'outputs_match' in results:
                    score += 4.0
            except:
                pass
            print(f"  {('✓' if score >= 8 else '△' if score >= 5 else '✗')} 接口设计: {score:.1f}/10")
            return score
        except Exception as e:
            print(f'  ✗ 接口设计: ERROR - {str(e)}')
            return 0.0

    def test_edge_cases(self) -> float:
        """测试边界情况处理"""
        score = 0.0
        try:
            try:
                model = nn.Sequential(nn.Linear(5, 3))
                x = torch.randn(2, 5)
                ckpt_model = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=1)
                output = ckpt_model.forward(x)
                score += 2.5
            except:
                pass
            try:
                model = nn.Sequential(nn.Linear(5, 3), nn.ReLU(), nn.Linear(3, 2))
                x = torch.randn(2, 5, requires_grad=False)
                ckpt_model = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
                output = ckpt_model.forward(x)
                score += 2.5
            except:
                pass
            try:
                model = nn.Sequential(nn.Linear(5, 3), nn.ReLU())
                ckpt_model = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=10)
                score += 2.5
            except:
                pass
            try:
                model = nn.Sequential(nn.Linear(5, 3))
                try:
                    ckpt_model = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=0)
                except (ValueError, AssertionError):
                    score += 2.5
            except:
                pass
            print(f"  {('✓' if score >= 8 else '△' if score >= 5 else '✗')} 边界情况处理: {score:.1f}/10")
            return score
        except Exception as e:
            print(f'  ✗ 边界情况处理: ERROR - {str(e)}')
            return 0.0

    def test_performance_monitoring(self) -> float:
        """测试性能监控"""
        score = 0.0
        try:
            model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
            ckpt_model = CheckpointedModel(model, use_checkpointing=True, checkpoint_segments=2)
            x = torch.randn(4, 10)
            _ = ckpt_model.forward(x)
            try:
                stats = ckpt_model.get_memory_stats()
                if isinstance(stats, dict):
                    score += 3.0
                    required_keys = ['peak_allocated', 'current_allocated', 'checkpointing_enabled']
                    if all((k in stats for k in required_keys)):
                        score += 3.0
                    if 'peak_mb' in stats or 'current_mb' in stats:
                        score += 2.0
            except:
                pass
            try:
                if hasattr(ckpt_model, 'reset_memory_stats'):
                    ckpt_model.reset_memory_stats()
                    score += 2.0
            except:
                pass
            print(f"  {('✓' if score >= 8 else '△' if score >= 5 else '✗')} 性能监控: {score:.1f}/10")
            return score
        except Exception as e:
            print(f'  ✗ 性能监控: ERROR - {str(e)}')
            return 0.0


def test_output_consistency_simple_score():
    assert ActivationCheckpointingEvaluator().test_output_consistency_simple() == 10


def test_output_consistency_complex_score():
    assert ActivationCheckpointingEvaluator().test_output_consistency_complex() == 10


def test_gradient_correctness_score():
    assert ActivationCheckpointingEvaluator().test_gradient_correctness() == 10


def test_multiple_segments_score():
    assert ActivationCheckpointingEvaluator().test_multiple_segments() == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory accounting")

def test_memory_reduction_medium_score():
    assert ActivationCheckpointingEvaluator().test_memory_reduction_medium() == 15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory accounting")

def test_memory_reduction_deep_score():
    assert ActivationCheckpointingEvaluator().test_memory_reduction_deep() == 15


def test_interface_design_score():
    assert ActivationCheckpointingEvaluator().test_interface_design() == 10


def test_edge_cases_score():
    assert ActivationCheckpointingEvaluator().test_edge_cases() == 10


def test_performance_monitoring_score():
    assert ActivationCheckpointingEvaluator().test_performance_monitoring() == 10
